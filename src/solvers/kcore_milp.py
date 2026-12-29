import time
import igraph as ig
import pandas as pd
from src.solvers.common import get_milp_solver, evaluate_freeze_set
from src.solvers.baseline_milp import STATUS_MAP


def solve_kcore_milp(
    g_cand: ig.Graph,
    inst: dict,
    k: int = 2,
    budget: int = 500,
    fp_epsilon: float = 100.0,
    alpha: float = 1.0,
    time_limit_s: float = 300.0,
) -> dict:
    """
    Peel g_cand to its k-core, solve the epsilon-constraint MILP on the reduced graph,
    and evaluate the resulting freeze set on the full candidate graph inst.
    """
    t0 = time.perf_counter()

    # 1. Structural k-core reduction
    cores = g_cand.coreness(mode="all")
    keep = [i for i, c in enumerate(cores) if c >= k]
    old_to_new = {old: new for new, old in enumerate(keep)}

    sub_edges = [
        (old_to_new[u], old_to_new[v], inst["edge_risk"][e_idx])
        for e_idx, (u, v) in enumerate(inst["edges"])
        if u in old_to_new and v in old_to_new
    ]

    n_sub = len(keep)
    m_sub = len(sub_edges)

    # 2. Build reduced MILP
    solver, backend = get_milp_solver(time_limit_s=time_limit_s)
    p = inst["p"]
    fp_cost = inst["fp_cost"]

    x = [solver.BoolVar(f"x_{i}") for i in range(n_sub)]
    y = [solver.NumVar(0.0, 1.0, f"y_{e}") for e in range(m_sub)]

    for e_idx, (u, v, _) in enumerate(sub_edges):
        solver.Add(y[e_idx] <= x[u] + x[v])

    solver.Add(solver.Sum(x) <= budget)
    solver.Add(solver.Sum(fp_cost[keep[i]] * x[i] for i in range(n_sub)) <= fp_epsilon)

    obj = solver.Sum(r * y[e_idx] for e_idx, (_, _, r) in enumerate(sub_edges)) + alpha * solver.Sum(
        p[keep[i]] * x[i] for i in range(n_sub)
    )
    solver.Maximize(obj)

    build_time = time.perf_counter() - t0
    t_solve = time.perf_counter()
    status_code = solver.Solve()
    solve_time = time.perf_counter() - t_solve

    status = STATUS_MAP.get(status_code, str(status_code))
    if status in ("OPTIMAL", "FEASIBLE"):
        frozen_idx = [keep[i] for i in range(n_sub) if x[i].solution_value() > 0.5]
        # Compute full-graph objective value for apples-to-apples comparison
        frozen_set = set(frozen_idx)
        full_obj = sum(
            inst["edge_risk"][e_idx]
            for e_idx, (u, v) in enumerate(inst["edges"])
            if u in frozen_set or v in frozen_set
        ) + alpha * sum(p[i] for i in frozen_set)
    else:
        frozen_idx = []
        full_obj = 0.0

    metrics = evaluate_freeze_set(inst, frozen_idx)
    return {
        "method": f"kCore_k{k}_MILP",
        "backend": backend,
        "fp_epsilon": fp_epsilon,
        "budget": budget,
        "sub_nodes": n_sub,
        "sub_edges": m_sub,
        "status": status,
        "build_time_s": round(build_time, 2),
        "solve_time_s": round(solve_time, 2),
        "total_time_s": round(build_time + solve_time, 2),
        "obj_val": round(full_obj, 2),
        **metrics,
    }


def run_kcore_sweep(
    g_cand: ig.Graph,
    inst: dict,
    epsilons: list[float],
    k: int = 2,
    budget: int = 500,
    time_limit_s: float = 300.0,
) -> pd.DataFrame:
    rows = []
    for eps in epsilons:
        res = solve_kcore_milp(
            g_cand, inst, k=k, budget=budget, fp_epsilon=eps, time_limit_s=time_limit_s
        )
        print(
            f"k={k} | eps={eps:6.1f} | nodes={res['sub_nodes']:,} | {res['status']:8s} | "
            f"{res['total_time_s']:5.2f}s | caught={res['true_illicit_caught']:3d} | "
            f"FP={res['true_fp']:3d} | blocked_edges={res['blocked_illicit_edges']:3d}"
        )
        rows.append(res)
    return pd.DataFrame(rows)