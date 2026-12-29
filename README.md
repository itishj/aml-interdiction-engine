# AML Financial Fraud Interdiction Engine

An end-to-end **Predict-then-Optimize** anti-money laundering (AML) decision engine built on the IBM `HI-Small` transaction dataset. Rather than flagging accounts solely by ML risk score, this pipeline pairs **calibrated graph-feature risk modeling (XGBoost)** with a **bi-objective $\epsilon$-constraint Pareto MILP (Google OR-Tools + HiGHS)** to maximize illicit network disruption while strictly capping expected customer false positives.

![5-Way Pareto Frontier and Runtime Benchmark](results/pareto_frontier_5way.png)

---

## System Architecture

```text
Raw Transactions (HI-Small, Sept 1–10, 2022)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Layer 1: Data & Graph Pipeline (DuckDB + igraph)         │
│ • 60/20/20 chronological split (Train / Val / Test)      │
│ • Directed transaction graph + k-core & PageRank         │
│ • Domain AML features (smurfing avg_out_usd, pass-thru)  │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Layer 2: Calibrated Risk Scoring (XGBoost vs. LightGBM)  │
│ • Unweighted log-loss for calibrated probabilities p_i   │
│ • Extracts Test Candidate Subgraph G_C (top 0.5% + 1-hop)│
│   → 39,607 nodes | 42,125 edges | 40.3% illicit recall   │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Layer 3: Prescriptive Pareto MILP (OR-Tools + HiGHS)     │
│ • Maximize expected illicit edge disruption              │
│ • Subject to freeze budget (B ≤ 500) & FP cap (≤ ε)      │
│ • 5-way solver benchmark: Baseline, k-Core, Leiden,      │
│   Naive Benders (v1), and LP-Warmstarted Benders (v2)    │
└──────────────────────────────────────────────────────────┘
```

---

## Key Results

### 1. Layer 2: Predictive Model Benchmark (Validation Split: 235,308 Accounts)

| Model | Train Time | Val PR-AUC | Val ROC-AUC | Val Brier | Recall@500 | Recall@2000 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **1.27s** | **0.0850** | **0.8202** | **0.006089** | **7.55%** | **17.37%** |
| LightGBM | 2.18s | 0.0695 | 0.8165 | 0.006122 | 5.95% | 14.23% |

**Top Predictive Features (XGBoost Gain):**

| Rank | Feature | Gain Share | Signal Type |
| :---: | :--- | :---: | :--- |
| 1 | `core_all` | 19.3% | Undirected $k$-core structural centrality |
| 2 | `total_degree` | 8.9% | Total counterparty connectivity |
| 3 | `in_degree` | 8.5% | Incoming fan-in connectivity |
| 4 | `core_out` | 7.7% | Outgoing $k$-core structural centrality |
| 5 | `avg_out_usd` | 5.6% | Engineered smurfing / transfer-splitting metric |

---

### 2. Layer 3: 5-Way Prescriptive Solver Benchmark (Test Subgraph $G_C$: 39,607 Nodes, 42,125 Edges)

Evaluated across expected false-positive caps $\epsilon \in \{25, 100, 400\}$ with operational freeze budget $B = 500$ (full 5-point sweep saved in `results/pareto_benchmark_5way.csv`):

| Solver | $\epsilon$ Cap | Status | Time (s) | Launderers Caught | True FP | Precision | Illicit Edges Blocked |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_MILP`** | 25 | `OPTIMAL` | 38.36 | 17 | 32 | 34.69% | 123 |
| **`kCore_k2_MILP`** | 25 | `OPTIMAL` | **1.33** | **20** | 30 | 40.00% | **132** |
| **`Leiden_Decomp`** | 25 | `FEASIBLE` | 7.50 | 17 | **24** | **41.46%** | 123 |
| **`Benders_Exact` (v1)** | 25 | `NOT_SOLVED` | 475.22 | 0 | 0 | 0.00% | 0 |
| **`Benders_WarmStart` (v2)** | 25 | `OPTIMAL` | 2.15 | 16 | 33 | 32.65% | 121 |
| **`Baseline_MILP`** | 100 | `OPTIMAL` | 38.31 | 31 | 116 | 21.09% | 169 |
| **`kCore_k2_MILP`** | 100 | `OPTIMAL` | **1.10** | 31 | 114 | 21.38% | 168 |
| **`Leiden_Decomp`** | 100 | `FEASIBLE` | 7.76 | 18 | **108** | 14.29% | 135 |
| **`Benders_Exact` (v1)** | 100 | `NOT_SOLVED` | 460.45 | 0 | 0 | 0.00% | 0 |
| **`Benders_WarmStart` (v2)** | 100 | `OPTIMAL` | 2.07 | **34** | 114 | **22.97%** | **173** |
| **`Baseline_MILP`** | 400 | `OPTIMAL` | 38.05 | 66 | 434 | 13.20% | 286 |
| **`kCore_k2_MILP`** | 400 | `OPTIMAL` | **4.92** | 53 | 441 | 10.73% | 229 |
| **`Leiden_Decomp`** | 400 | `FEASIBLE` | 7.69 | 35 | **416** | 7.76% | 159 |
| **`Benders_Exact` (v1)** | 400 | `NOT_SOLVED` | 471.86 | 0 | 0 | 0.00% | 0 |
| **`Benders_WarmStart` (v2)** | 400 | `FEASIBLE` | 20.73 | **68** | 432 | **13.60%** | **288** |

**Solver Trade-Off Summary:**

| Solver | Speedup vs. Baseline | Best Operating Regime | Key Engineering Finding |
| :--- | :---: | :--- | :--- |
| **`Baseline_MILP`** | 1.0× (~38s) | Reference benchmark | Proves global optimality on full 39.6K-node graph; verifies XGBoost calibration (`true_fp` tracks $\epsilon$). |
| **`Benders_WarmStart` (v2)** | **1.8× – 18.5×** | **Overall winner ($\epsilon \ge 50$)** | LP-relaxation cuts + active-support restriction (~20× sparser cuts) match Baseline within 0.09% obj and dominate hidden ground truth. |
| **`kCore_k2_MILP`** | **7.7× – 34.8×** | **Strict FP budgets ($\epsilon \le 50$)** | Peels 84.6% of nodes (39.6K $\rightarrow$ 6.1K), doubling illicit density and beating Baseline at $\epsilon = 25$; hits recall ceiling at high $\epsilon$. |
| **`Leiden_Decomp`** | ~5.0× (~7.7s) | Precision-first ($\epsilon = 25$) | Top 25 communities capture 96.9% of internal risk, but static budget splits and severed bridge edges hurt scaling. |
| **`Benders_Exact` (v1)** | Stalled (~470s) | Diagnostic baseline | Cold-start dense cuts (~39.6K nonzeros/row) choke HiGHS presolve (`NOT_SOLVED`), motivating v2. |

---

## Repository Structure

```text
aml-interdiction-engine/
├── DECISIONS.md                  # Engineering log: design choices, trade-offs & evidence
├── README.md
├── notebooks/
│   └── 01_eda.ipynb              # End-to-end EDA, Layer 2 training & Layer 3 benchmark
├── results/
│   ├── pareto_benchmark_5way.csv # Full 5-solver benchmark metrics across all ε
│   └── pareto_frontier_5way.png  # 3-panel Pareto frontier & runtime comparison
└── src/
    ├── data_loader.py            # DuckDB ingestion, USD normalization & chronological splits
    ├── graph_builder.py          # igraph directed graph, k-core profiling & feature engineering
    ├── model.py                  # XGBoost vs. LightGBM calibration & ranking benchmark
    └── solvers/
        ├── common.py             # Shared MILP instance builder & hidden ground-truth evaluator
        ├── baseline_milp.py      # Full non-peeled ε-constraint Pareto MILP (OR-Tools + HiGHS)
        ├── kcore_milp.py         # Structural k-core graph reduction + MILP
        ├── leiden_heuristic.py   # Risk-weighted Leiden community decomposition heuristic
        ├── benders.py            # v1: Naive cold-start Benders decomposition
        └── benders_warmstart.py  # v2: LP-warmstarted & support-restricted Benders decomposition
```

---

## Quickstart

1. **Clone & install dependencies** (macOS Apple Silicon requires `brew install libomp` for LightGBM):
   ```bash
   git clone <https://github.com/itishj/aml-interdiction-engine.git>
   cd aml-interdiction-engine
   python3 -m venv venv && source venv/bin/activate
   pip install duckdb igraph xgboost lightgbm scikit-learn ortools pandas numpy matplotlib
   ```
2. **Download the IBM AML `HI-Small` dataset** (`HI-Small_Trans.csv` and `HI-Small_accounts.csv`) into `data/`.
3. **Run the end-to-end pipeline** in `notebooks/01_eda.ipynb`.

For full mathematical formulations, feature selection rationale, and solver diagnostics, see [`DECISIONS.md`](DECISIONS.md).