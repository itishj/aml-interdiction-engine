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

---

## Key Results

### 1. Layer 2: Predictive Model Benchmark (Validation Split: 235,308 Accounts)
Trained on `train` (Sept 1–6) and evaluated on unseen `val` (Sept 7–8) using unweighted log-loss to preserve probability calibration for downstream optimization:

| Model | Train Time | Val PR-AUC | Val ROC-AUC | Val Brier | Recall@500 | Recall@2000 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **1.27s** | **0.0850** | **0.8202** | **0.006089** | **7.55%** | **17.37%** |
| LightGBM | 2.18s | 0.0695 | 0.8165 | 0.006122 | 5.95% | 14.23% |

* **Graph topology drives predictive power:** `core_all` (#1, 19.3% gain), `total_degree` (8.9%), `in_degree` (8.5%), and `core_out` (7.7%) dominated feature importance, with the engineered smurfing feature `avg_out_usd` ranking #5 (5.6%).
* **Calibration verified on Test:** Across the Pareto sweep, actual hidden false positives tracked the expected false-positive cap $\epsilon$ within ~2–10%.

---

### 2. Layer 3: 5-Way Prescriptive Solver Benchmark (Test Subgraph $G_C$: 39,607 Nodes, 42,125 Edges)

We formulate an NP-hard network interdiction MILP maximizing expected illicit edge disruption $\sum_{(i,j)} r_{ij} y_{ij} + \alpha \sum_i p_i x_i$ subject to $y_{ij} \le x_i + x_j$, freeze budget $\sum_i x_i \le 500$, and expected false-positive cap $\sum_i (1 - p_i) x_i \le \epsilon$ swept across $\epsilon \in \{25, 50, 100, 200, 400\}$.

| Solver | $\epsilon = 25$ (Time / Caught / FP) | $\epsilon = 100$ (Time / Caught / FP) | $\epsilon = 400$ (Time / Caught / FP) | Max Illicit Edges Blocked | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_MILP`** | 38.36s / 17 / 32 | 38.31s / 31 / 116 | 38.05s / 66 / 434 | 286 | `OPTIMAL` |
| **`kCore_k2_MILP`** | **1.33s / 20 / 30** | **1.10s** / 31 / 114 | **4.92s** / 53 / 441 | 229 | `OPTIMAL` |
| **`Leiden_Decomp`** | 7.50s / 17 / **24** | 7.76s / 18 / 108 | 7.69s / 35 / 416 | 159 | `FEASIBLE` |
| **`Benders_Exact` (v1)** | 475.22s / 0 / 0 | 460.45s / 0 / 0 | 471.86s / 0 / 0 | 0 | `NOT_SOLVED` |
| **`Benders_WarmStart` (v2)** | 2.15s / 16 / 33 | **2.07s / 34 / 114** | **20.73s / 68 / 432** | **288** | `OPTIMAL` / `FEASIBLE` |

#### Engineering Takeaways
1. **Diagnosing & Fixing Benders Decomposition (`benders.py` $\rightarrow$ `benders_warmstart.py`):** Naive cold-start Benders generated dense optimality cuts (~39.6K nonzeros/row) that stalled HiGHS for ~470s (`NOT_SOLVED`). Adding a **0.05s ratio-greedy primal warm-start**, **McDaniel & Devine LP-relaxation cuts (Phase 1)**, and **active-support restriction (Phase 2)** shrank cut density ~20×—delivering an **18× speedup over Baseline MILP** at $\epsilon \le 100$ (**2.04–2.15s**) while matching Baseline's objective within **0.09%** and dominating the hidden ground-truth Pareto frontier for $\epsilon \ge 50$.
2. **$k$-Core Structural Reduction (`k = 2`) Excels Under Strict FP Budgets:** Peeling degree-1 leaves stripped 84.6% of nodes (39,607 $\rightarrow$ 6,082) and nearly doubled illicit density (1.42% $\rightarrow$ 2.63%). At $\epsilon = 25$ and $\epsilon = 50$, `kCore_k2_MILP` ran **11×–35× faster** and outperformed the full Baseline MILP on hidden ground truth by filtering noisy peripheral outliers.
3. **Leiden Community Decomposition (`top_communities = 25`):** Captured 96.9% of internal risk in 7.5–9.0s and achieved the highest precision at $\epsilon = 25$ (**41.46%**), but static proportional budget allocation and severed inter-community bridge edges limited scaling at larger $\epsilon$.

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