import time
import igraph as ig
import numpy as np
import pandas as pd
from src.solvers.common import get_milp_solver, evaluate_freeze_set


def _solve_community_milp(
    nodes: list[int],
    sub_edges: list[tuple[int, int, float]],
    p: np.ndarray,
    fp_cost: np.ndarray,
    budget_c: int,
    eps_c: float,
    alpha: float,
    time_limit_s: float,
) -> list[int]:
    if not nodes or budget_c <= 0 or eps_c <= 0:
        return []

    solver, _ = get_milp_solver(time_limit_s=time_limit_s)
    n_c = len(nodes)
    m_c = len(sub_edges)

    x = [solver.BoolVar(f"x_{i}") for i in range(n_c)]
    y = [solver.NumVar(0.0, 1.0, f"y_{e}") for e in range(m_c)]

    for e_idx, (u, v, _) in enumerate(sub_edges):
        solver.Add(y[e_idx] <= x[u] + x[v])

    solver.Add(solver.Sum(x) <= budget_c)
    solver.Add(solver.Sum(fp_cost[nodes[i]] * x[i] for i in range(n_c)) <= eps_c)

    obj = solver.Sum(r * y[e_idx] for e_idx, (_, _, r) in enumerate(sub_edges)) + alpha * solver.Sum(
        p[nodes[i]] * x[i] for i in range(n_c)
    )
    solver.Maximize(obj)
    status = solver.Solve()

    if status in (0, 1):  # OPTIMAL or FEASIBLE
        return [nodes[i] for i in range(n_c) if x[i].solution_value() > 0.5]
    return []


def solve_leiden_heuristic(
    g_cand: ig.Graph,
    inst: dict,
    budget: int = 500,
    fp_epsilon: float = 100.0,
    top_communities: int = 25,
    alpha: float = 1.0,
    time_limit_s: float = 300.0,
) -> dict:
    """
    Partition g_cand using Leiden community detection (weighted by expected edge risk),
    allocate (budget, fp_epsilon) proportionally across the top_communities highest-risk
    communities, solve independent sub-MILPs, and evaluate on the full candidate graph.
    """
    t0 = time.perf_counter()
    p = inst["p"]
    fp_cost = inst["fp_cost"]

    # 1. Leiden community detection on risk-weighted undirected graph
    g_tmp = g_cand.copy()
    g_tmp.es["risk"] = inst["edge_risk"].tolist()
    g_undir = g_tmp.as_undirected(mode="collapse", combine_edges={"risk": "sum"})
    partition = g_undir.community_leiden(objective_function="modularity", weights="risk")

    # Group internal edges per community
    membership = partition.membership
    comm_nodes = {c: list(members) for c, members in enumerate(partition)}
    comm_edges = {c: [] for c in comm_nodes}
    comm_risk = {c: float(sum(p[i] for i in members)) for c, members in comm_nodes.items()}

    for e_idx, (u, v) in enumerate(inst["edges"]):
        cu, cv = membership[u], membership[v]
        if cu == cv:
            r = float(inst["edge_risk"][e_idx])
            comm_edges[cu].append((u, v, r))
            comm_risk[cu] += r

    # 2. Select top risk-bearing communities and allocate budget & fp_epsilon
    ranked = sorted(comm_risk.keys(), key=lambda c: comm_risk[c], reverse=True)[:top_communities]
    total_risk = sum(comm_risk[c] for c in ranked)

    t_decomp = time.perf_counter() - t0
    t_solve_start = time.perf_counter()

    frozen_idx = []
    if total_risk > 0:
        shares = [comm_risk[c] / total_risk for c in ranked]
        budgets = [int(np.floor(budget * s)) for s in shares]
        rem = budget - sum(budgets)
        for idx in range(min(rem, len(budgets))):
            budgets[idx] += 1

        per_comm_limit = max(1.0, time_limit_s / max(len(ranked), 1))

        for c, share, b_c in zip(ranked, shares, budgets):
            eps_c = fp_epsilon * share
            nodes_c = comm_nodes[c]
            if b_c <= 0 or eps_c < float(min(fp_cost[i] for i in nodes_c)):
                continue

            old_to_new = {old: new for new, old in enumerate(nodes_c)}
            local_edges = [(old_to_new[u], old_to_new[v], r) for (u, v, r) in comm_edges[c]]

            chosen = _solve_community_milp(
                nodes_c, local_edges, p, fp_cost, b_c, eps_c, alpha, per_comm_limit
            )
            frozen_idx.extend(chosen)

    solve_time = time.perf_counter() - t_solve_start

    frozen_set = set(frozen_idx)
    full_obj = sum(
        inst["edge_risk"][e_idx]
        for e_idx, (u, v) in enumerate(inst["edges"])
        if u in frozen_set or v in frozen_set
    ) + alpha * sum(p[i] for i in frozen_set)

    metrics = evaluate_freeze_set(inst, frozen_idx)
    return {
        "method": "Leiden_Decomp",
        "backend": "HIGHS",
        "fp_epsilon": fp_epsilon,
        "budget": budget,
        "n_communities": len(partition),
        "status": "FEASIBLE",
        "build_time_s": round(t_decomp, 2),
        "solve_time_s": round(solve_time, 2),
        "total_time_s": round(t_decomp + solve_time, 2),
        "obj_val": round(full_obj, 2),
        **metrics,
    }


def run_leiden_sweep(
    g_cand: ig.Graph,
    inst: dict,
    epsilons: list[float],
    budget: int = 500,
    top_communities: int = 25,
    time_limit_s: float = 300.0,
) -> pd.DataFrame:
    rows = []
    for eps in epsilons:
        res = solve_leiden_heuristic(
            g_cand, inst, budget=budget, fp_epsilon=eps,
            top_communities=top_communities, time_limit_s=time_limit_s,
        )
        print(
            f"Leiden | eps={eps:6.1f} | comms={res['n_communities']:,} | "
            f"{res['total_time_s']:5.2f}s | caught={res['true_illicit_caught']:3d} | "
            f"FP={res['true_fp']:3d} | blocked_edges={res['blocked_illicit_edges']:3d}"
        )
        rows.append(res)
    return pd.DataFrame(rows)