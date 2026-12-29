import time
import numpy as np
import pandas as pd
from src.solvers.common import get_milp_solver, evaluate_freeze_set


def _greedy_warmstart(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    edge_risk: np.ndarray,
    p: np.ndarray,
    fp_cost: np.ndarray,
    budget: int,
    fp_epsilon: float,
    alpha: float,
) -> tuple[list[int], float, np.ndarray]:
    """Fast 0.05s ratio-greedy feasible freeze set to initialize Benders LB."""
    n = len(p)
    inc_risk = np.zeros(n, dtype=np.float64)
    np.add.at(inc_risk, u_arr, edge_risk)
    np.add.at(inc_risk, v_arr, edge_risk)
    score = (inc_risk + alpha * p) / np.maximum(fp_cost, 1e-6)
    order = np.argsort(score)[::-1]

    frozen = []
    used_fp = 0.0
    for idx in order:
        if len(frozen) >= budget:
            break
        c = float(fp_cost[idx])
        if used_fp + c <= fp_epsilon + 1e-9:
            frozen.append(int(idx))
            used_fp += c

    x_bar = np.zeros(n, dtype=np.int8)
    x_bar[frozen] = 1
    covered = (x_bar[u_arr] + x_bar[v_arr]) >= 1
    lb = float(edge_risk[covered].sum() + alpha * (p * x_bar).sum())
    return frozen, lb, order


def solve_benders_warmstart(
    inst: dict,
    budget: int = 500,
    fp_epsilon: float = 100.0,
    alpha: float = 1.0,
    time_limit_s: float = 60.0,
    lp_iters: int = 8,
    mip_iters: int = 8,
    active_pool_size: int = 2000,
    tol: float = 1e-3,
) -> dict:
    """
    Two-Phase (LP-Warmstarted + Support-Restricted) Benders Decomposition:
      Phase 1: Generate Benders cuts on the continuous LP relaxation (fast).
      Phase 2: Restrict binary Master to the LP active support + top-K risk pool
               so dense cuts shrink ~20x and HiGHS solves in seconds.
    """
    t0 = time.perf_counter()

    n = inst["n_nodes"]
    p = inst["p"]
    fp_cost = inst["fp_cost"]
    edges = inst["edges"]
    edge_risk = inst["edge_risk"]

    u_arr = np.array([u for u, _ in edges], dtype=np.int64)
    v_arr = np.array([v for _, v in edges], dtype=np.int64)
    total_edge_risk = float(edge_risk.sum())

    # 0. Fast greedy feasible warm-start for initial Lower Bound
    best_frozen, best_lb, score_order = _greedy_warmstart(
        u_arr, v_arr, edge_risk, p, fp_cost, budget, fp_epsilon, alpha
    )

    init_marginal = np.zeros(n, dtype=np.float64)
    np.add.at(init_marginal, u_arr, edge_risk)
    np.add.at(init_marginal, v_arr, edge_risk)

    cuts = [(0.0, init_marginal.copy())]

    # ------------------------------------------------------------------
    # Phase 1: LP Relaxation Benders Cuts (fast continuous solves)
    # ------------------------------------------------------------------
    lp_master, backend = get_milp_solver(time_limit_s=15.0)
    x_lp = [lp_master.NumVar(0.0, 1.0, f"x_{i}") for i in range(n)]
    theta_lp = lp_master.NumVar(0.0, total_edge_risk, "theta")

    lp_master.Add(lp_master.Sum(x_lp) <= budget)
    lp_master.Add(lp_master.Sum(float(fp_cost[i]) * x_lp[i] for i in range(n)) <= fp_epsilon)
    nz0 = np.flatnonzero(init_marginal > 1e-12)
    lp_master.Add(
        theta_lp - lp_master.Sum(float(init_marginal[i]) * x_lp[int(i)] for i in nz0) <= 0.0
    )
    lp_master.Maximize(theta_lp + alpha * lp_master.Sum(float(p[i]) * x_lp[i] for i in range(n)))

    lp_support = set(best_frozen)
    for _ in range(lp_iters):
        if time.perf_counter() - t0 > time_limit_s * 0.4:
            break
        code = lp_master.Solve()
        if code not in (0, 1):
            break

        x_val = np.array([x_lp[i].solution_value() for i in range(n)], dtype=np.float64)
        lp_support.update(np.flatnonzero(x_val > 1e-4).tolist())

        y_val = np.minimum(1.0, x_val[u_arr] + x_val[v_arr])
        q_val = float((edge_risk * y_val).sum())
        theta_val = theta_lp.solution_value()

        if (theta_val - q_val) / max(q_val, 1e-9) <= tol:
            break

        uncov = (x_val[u_arr] + x_val[v_arr]) < 1.0 - 1e-9
        marginal = np.zeros(n, dtype=np.float64)
        np.add.at(marginal, u_arr[uncov], edge_risk[uncov])
        np.add.at(marginal, v_arr[uncov], edge_risk[uncov])

        q_const = float(edge_risk[~uncov].sum())
        cuts.append((q_const, marginal))
        nz = np.flatnonzero(marginal > 1e-12)
        lp_master.Add(
            theta_lp - lp_master.Sum(float(marginal[i]) * x_lp[int(i)] for i in nz) <= q_const
        )

    # Active support for Phase 2: LP support + top-K greedy-ranked nodes
    lp_support.update(score_order[:active_pool_size].tolist())
    active = sorted(lp_support)
    n_act = len(active)

    build_time = time.perf_counter() - t0
    t_mip_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Phase 2: Support-Restricted Binary Master Problem (20x sparser cuts)
    # ------------------------------------------------------------------
    mip_master, _ = get_milp_solver(time_limit_s=time_limit_s)
    x = [mip_master.BoolVar(f"x_{i}") for i in range(n_act)]
    theta = mip_master.NumVar(0.0, total_edge_risk, "theta")

    mip_master.Add(mip_master.Sum(x) <= budget)
    mip_master.Add(mip_master.Sum(float(fp_cost[active[i]]) * x[i] for i in range(n_act)) <= fp_epsilon)

    for q_c, marg in cuts:
        mip_master.Add(
            theta - mip_master.Sum(float(marg[active[i]]) * x[i] for i in range(n_act) if marg[active[i]] > 1e-12)
            <= q_c
        )

    mip_master.Maximize(theta + alpha * mip_master.Sum(float(p[active[i]]) * x[i] for i in range(n_act)))

    best_ub = float("inf")
    iters = 0
    status = "FEASIBLE"

    for it in range(1, mip_iters + 1):
        remaining = time_limit_s - (time.perf_counter() - t0)
        if remaining <= 2.0:
            break

        iters = it
        mip_master.SetTimeLimit(int(min(remaining, 10.0) * 1000))
        code = mip_master.Solve()
        if code not in (0, 1):
            break

        ub = mip_master.Objective().Value()
        best_ub = min(best_ub, ub)

        x_bar = np.zeros(n, dtype=np.int8)
        for i in range(n_act):
            if x[i].solution_value() > 0.5:
                x_bar[active[i]] = 1

        covered = (x_bar[u_arr] + x_bar[v_arr]) >= 1
        q_val = float(edge_risk[covered].sum())
        lb = q_val + float(alpha * (p * x_bar).sum())

        if lb > best_lb:
            best_lb = lb
            best_frozen = np.flatnonzero(x_bar).tolist()

        if (best_ub - best_lb) / max(abs(best_lb), 1e-9) <= tol:
            status = "OPTIMAL"
            break

        uncov = ~covered
        marginal = np.zeros(n, dtype=np.float64)
        np.add.at(marginal, u_arr[uncov], edge_risk[uncov])
        np.add.at(marginal, v_arr[uncov], edge_risk[uncov])
        mip_master.Add(
            theta - mip_master.Sum(float(marginal[active[i]]) * x[i] for i in range(n_act) if marginal[active[i]] > 1e-12)
            <= q_val
        )

    solve_time = time.perf_counter() - t_mip_start
    metrics = evaluate_freeze_set(inst, best_frozen)
    return {
        "method": "Benders_WarmStart",
        "backend": backend,
        "fp_epsilon": fp_epsilon,
        "budget": budget,
        "active_nodes": n_act,
        "lp_cuts": len(cuts),
        "benders_iters": iters,
        "status": status,
        "build_time_s": round(build_time, 2),
        "solve_time_s": round(solve_time, 2),
        "total_time_s": round(build_time + solve_time, 2),
        "obj_val": round(max(best_lb, 0.0), 2),
        **metrics,
    }


def run_benders_warmstart_sweep(
    inst: dict,
    epsilons: list[float],
    budget: int = 500,
    time_limit_s: float = 60.0,
) -> pd.DataFrame:
    rows = []
    for eps in epsilons:
        res = solve_benders_warmstart(inst, budget=budget, fp_epsilon=eps, time_limit_s=time_limit_s)
        print(
            f"Benders_WS | eps={eps:6.1f} | active={res['active_nodes']:,} | lp_cuts={res['lp_cuts']:2d} | "
            f"mip_iters={res['benders_iters']:2d} | {res['status']:8s} | {res['total_time_s']:5.2f}s | "
            f"caught={res['true_illicit_caught']:3d} | FP={res['true_fp']:3d} | "
            f"blocked_edges={res['blocked_illicit_edges']:3d}"
        )
        rows.append(res)
    return pd.DataFrame(rows)