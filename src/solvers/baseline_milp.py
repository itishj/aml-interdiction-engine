import time
import pandas as pd
from src.solvers.common import get_milp_solver, evaluate_freeze_set

STATUS_MAP = {
    0: "OPTIMAL",
    1: "FEASIBLE",
    2: "INFEASIBLE",
    3: "UNBOUNDED",
    4: "ABNORMAL",
    6: "NOT_SOLVED",
}


def solve_baseline_milp(
    inst: dict,
    budget: int = 500,
    fp_epsilon: float = 100.0,
    alpha: float = 1.0,
    time_limit_s: float = 300.0,
) -> dict:
    """
    Solve the non-peeled epsilon-constraint Pareto AML Interdiction MILP:
        max  sum_{(i,j)} r_ij * y_ij + alpha * sum_i p_i * x_i
        s.t. y_ij <= x_i + x_j               for all (i,j) in E_C
             sum_i x_i <= budget
             sum_i (1 - p_i) * x_i <= fp_epsilon
             x_i in {0, 1},  0 <= y_ij <= 1
    """
    t0 = time.perf_counter()
    solver, backend = get_milp_solver(time_limit_s=time_limit_s)

    n = inst["n_nodes"]
    m = inst["n_edges"]
    p = inst["p"]
    fp_cost = inst["fp_cost"]
    edges = inst["edges"]
    edge_risk = inst["edge_risk"]

    # Decision variables
    x = [solver.BoolVar(f"x_{i}") for i in range(n)]
    y = [solver.NumVar(0.0, 1.0, f"y_{e}") for e in range(m)]

    # 1. Edge-interdiction coupling: y_ij <= x_i + x_j
    for e_idx, (u, v) in enumerate(edges):
        solver.Add(y[e_idx] <= x[u] + x[v])

    # 2. Operational freeze budget
    solver.Add(solver.Sum(x) <= budget)

    # 3. Epsilon-constraint: cap expected false positives
    solver.Add(solver.Sum(fp_cost[i] * x[i] for i in range(n)) <= fp_epsilon)

    # Objective: maximize expected illicit network disruption
    obj = solver.Sum(edge_risk[e] * y[e] for e in range(m)) + alpha * solver.Sum(
        p[i] * x[i] for i in range(n)
    )
    solver.Maximize(obj)

    build_time = time.perf_counter() - t0
    t_solve = time.perf_counter()
    status_code = solver.Solve()
    solve_time = time.perf_counter() - t_solve

    status = STATUS_MAP.get(status_code, str(status_code))
    if status in ("OPTIMAL", "FEASIBLE"):
        frozen_idx = [i for i in range(n) if x[i].solution_value() > 0.5]
        obj_val = solver.Objective().Value()
    else:
        frozen_idx = []
        obj_val = 0.0

    metrics = evaluate_freeze_set(inst, frozen_idx)
    return {
        "method": "Baseline_MILP",
        "backend": backend,
        "fp_epsilon": fp_epsilon,
        "budget": budget,
        "status": status,
        "build_time_s": round(build_time, 2),
        "solve_time_s": round(solve_time, 2),
        "total_time_s": round(build_time + solve_time, 2),
        "obj_val": round(obj_val, 2),
        **metrics,
    }


def run_pareto_sweep(
    inst: dict,
    epsilons: list[float],
    budget: int = 500,
    time_limit_s: float = 300.0,
) -> pd.DataFrame:
    rows = []
    for eps in epsilons:
        res = solve_baseline_milp(inst, budget=budget, fp_epsilon=eps, time_limit_s=time_limit_s)
        print(
            f"eps={eps:6.1f} | {res['status']:8s} | {res['total_time_s']:6.2f}s | "
            f"caught={res['true_illicit_caught']:3d} | FP={res['true_fp']:3d} | "
            f"blocked_edges={res['blocked_illicit_edges']:3d}"
        )
        rows.append(res)
    return pd.DataFrame(rows)