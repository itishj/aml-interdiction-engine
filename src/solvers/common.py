import igraph as ig
import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp


def get_milp_solver(time_limit_s: float = 300.0) -> tuple[pywraplp.Solver, str]:
    """Return a working MILP solver (HiGHS preferred, fallback to SCIP/CBC)."""
    for name in ("HIGHS", "HIGHS_MIXED_INTEGER_PROGRAMMING", "SCIP", "CBC"):
        solver = pywraplp.Solver.CreateSolver(name)
        if solver is not None:
            # Quick sanity check that this backend supports binary variables
            x = solver.BoolVar("test")
            solver.Maximize(x)
            if solver.Solve() == pywraplp.Solver.OPTIMAL:
                fresh = pywraplp.Solver.CreateSolver(name)
                fresh.SetTimeLimit(int(time_limit_s * 1000))
                return fresh, name
    raise RuntimeError("No MILP backend available in OR-Tools.")


def prepare_instance(g_cand: ig.Graph, cand_df: pd.DataFrame) -> dict:
    """
    Extract numpy arrays for the Pareto AML Interdiction MILP from g_cand and cand_df.
    """
    p = cand_df["p_illicit"].values.astype(np.float64)
    y_true = cand_df["is_illicit"].values.astype(np.int8)
    fp_cost = 1.0 - p

    edges = []
    edge_risk = []
    edge_usd = []
    edge_illicit = []

    for e in g_cand.es:
        u, v = e.source, e.target
        usd = float(e["total_usd"])
        p_edge = 1.0 - (1.0 - p[u]) * (1.0 - p[v])
        r_ij = np.log1p(usd) * p_edge

        edges.append((u, v))
        edge_risk.append(r_ij)
        edge_usd.append(usd)
        edge_illicit.append(int(e["has_illicit"] > 0))

    return {
        "n_nodes": g_cand.vcount(),
        "n_edges": g_cand.ecount(),
        "p": p,
        "fp_cost": fp_cost,
        "y_true": y_true,
        "edges": edges,
        "edge_risk": np.array(edge_risk, dtype=np.float64),
        "edge_usd": np.array(edge_usd, dtype=np.float64),
        "edge_illicit": np.array(edge_illicit, dtype=np.int8),
    }


def evaluate_freeze_set(inst: dict, frozen_idx: list[int]) -> dict:
    """
    Evaluate a solver's chosen freeze set against hidden ground-truth test labels.
    """
    frozen_set = set(frozen_idx)
    y_true = inst["y_true"]

    n_frozen = len(frozen_set)
    true_illicit_caught = int(sum(y_true[i] for i in frozen_set))
    true_fp = n_frozen - true_illicit_caught
    exp_fp = float(sum(inst["fp_cost"][i] for i in frozen_set))

    blocked_illicit_edges = 0
    blocked_illicit_usd = 0.0
    for (u, v), usd, is_ill in zip(inst["edges"], inst["edge_usd"], inst["edge_illicit"]):
        if is_ill and (u in frozen_set or v in frozen_set):
            blocked_illicit_edges += 1
            blocked_illicit_usd += usd

    return {
        "frozen_count": n_frozen,
        "exp_fp": round(exp_fp, 2),
        "true_illicit_caught": true_illicit_caught,
        "true_fp": true_fp,
        "precision_%": round(100.0 * true_illicit_caught / max(n_frozen, 1), 2),
        "blocked_illicit_edges": blocked_illicit_edges,
        "blocked_illicit_usd": round(blocked_illicit_usd, 2),
    }