import time
import numpy as np
import pandas as pd
from src.solvers.common import get_milp_solver, evaluate_freeze_set


def solve_benders(
    inst: dict,
    budget: int = 500,
    fp_epsilon: float = 100.0,
    alpha: float = 1.0,
    time_limit_s: float = 300.0,
    tol: float = 1e-4,
    max_iters: int = 200,
) -> dict:
    """
    Exact Benders Decomposition for the epsilon-constraint Pareto AML Interdiction MILP.

    Master Problem (only binary x_i + scalar theta, zero y_ij variables):
        max  theta + alpha * sum_i p_i * x_i
        s.t. sum_i x_i <= budget
             sum_i (1 - p_i) * x_i <= fp_epsilon
             theta <= Q(x_bar) + sum_i m_i(x_bar) * x_i   (Benders optimality cuts)
             x_i in {0, 1}, theta >= 0

    Subproblem (closed-form for any binary x_bar):
        Q(x_bar)     = sum_{e=(u,v) covered by x_bar} r_e
        m_i(x_bar)   = sum_{e incident to i, uncovered by x_bar} r_e
    """
    t0 = time.perf_counter()

    n = inst["n_nodes"]
    p = inst["p"]
    fp_cost = inst["fp_cost"]
    edges = inst["edges"]
    edge_risk = inst["edge_risk"]

    # Precompute numpy arrays for fast vectorized subproblem evaluation
    u_arr = np.array([u for u, _ in edges], dtype=np.int64)
    v_arr = np.array([v for _, v in edges], dtype=np.int64)
    total_edge_risk = float(edge_risk.sum())

    # Build Master Problem once (re-solved with added cuts each iteration)
    master, backend = get_milp_solver(time_limit_s=time_limit_s)
    x = [master.BoolVar(f"x_{i}") for i in range(n)]
    theta = master.NumVar(0.0, total_edge_risk, "theta")

    master.Add(master.Sum(x) <= budget)
    master.Add(master.Sum(fp_cost[i] * x[i] for i in range(n)) <= fp_epsilon)

    # Initial valid cut at x_bar = 0: theta <= sum_i (incident_risk_i) * x_i
    init_marginal = np.zeros(n, dtype=np.float64)
    np.add.at(init_marginal, u_arr, edge_risk)
    np.add.at(init_marginal, v_arr, edge_risk)
    master.Add(theta <= master.Sum(float(init_marginal[i]) * x[i] for i in range(n) if init_marginal[i] > 0))

    master.Maximize(theta + alpha * master.Sum(float(p[i]) * x[i] for i in range(n)))

    build_time = time.perf_counter() - t0
    t_solve_start = time.perf_counter()

    best_lb = -1.0
    best_ub = float("inf")
    best_frozen = []
    iters = 0
    status = "TIME_LIMIT"

    for it in range(1, max_iters + 1):
        elapsed = time.perf_counter() - t_solve_start
        remaining = time_limit_s - elapsed
        if remaining <= 0.5:
            break

        iters = it
        master.SetTimeLimit(int(remaining * 1000))
        code = master.Solve()
        if code not in (0, 1):  # not OPTIMAL or FEASIBLE
            status = "NOT_SOLVED"
            break

        ub = master.Objective().Value()
        best_ub = min(best_ub, ub)

        # Extract binary master solution x_bar
        x_bar = np.array([1 if x[i].solution_value() > 0.5 else 0 for i in range(n)], dtype=np.int8)

        # Closed-form Benders subproblem: evaluate covered vs. uncovered edges
        covered = (x_bar[u_arr] + x_bar[v_arr]) >= 1
        q_val = float(edge_risk[covered].sum())
        node_val = float(alpha * (p * x_bar).sum())
        lb = q_val + node_val

        if lb > best_lb:
            best_lb = lb
            best_frozen = np.flatnonzero(x_bar).tolist()

        # Check optimality gap between Master UB and true Subproblem LB
        rel_gap = (best_ub - best_lb) / max(abs(best_lb), 1e-9)
        if rel_gap <= tol:
            status = "OPTIMAL"
            break

        # Build exact Benders optimality cut: theta <= Q(x_bar) + sum_i m_i(x_bar) * x_i
        uncov_mask = ~covered
        marginal = np.zeros(n, dtype=np.float64)
        np.add.at(marginal, u_arr[uncov_mask], edge_risk[uncov_mask])
        np.add.at(marginal, v_arr[uncov_mask], edge_risk[uncov_mask])

        nz = np.flatnonzero(marginal > 1e-12)
        master.Add(theta - master.Sum(float(marginal[i]) * x[i] for i in nz) <= q_val)

    solve_time = time.perf_counter() - t_solve_start
    if status != "OPTIMAL" and best_frozen:
        status = "FEASIBLE"

    metrics = evaluate_freeze_set(inst, best_frozen)
    return {
        "method": "Benders_Exact",
        "backend": backend,
        "fp_epsilon": fp_epsilon,
        "budget": budget,
        "benders_iters": iters,
        "status": status,
        "build_time_s": round(build_time, 2),
        "solve_time_s": round(solve_time, 2),
        "total_time_s": round(build_time + solve_time, 2),
        "obj_val": round(max(best_lb, 0.0), 2),
        **metrics,
    }


def run_benders_sweep(
    inst: dict,
    epsilons: list[float],
    budget: int = 500,
    time_limit_s: float = 300.0,
) -> pd.DataFrame:
    rows = []
    for eps in epsilons:
        res = solve_benders(inst, budget=budget, fp_epsilon=eps, time_limit_s=time_limit_s)
        print(
            f"Benders | eps={eps:6.1f} | iters={res['benders_iters']:3d} | {res['status']:8s} | "
            f"{res['total_time_s']:6.2f}s | caught={res['true_illicit_caught']:3d} | "
            f"FP={res['true_fp']:3d} | blocked_edges={res['blocked_illicit_edges']:3d}"
        )
        rows.append(res)
    return pd.DataFrame(rows)