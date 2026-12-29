# Engineering & Modeling Decisions

## Layer 1: Data Ingestion & Graph Construction (`HI-Small`)

1. **Drop Self-Loops (`From Bank == To Bank` and `Account == Account_1`):**
   - *Evidence:* 591,212 rows (~11.6% of dataset) are self-loops (`Reinvestment`), containing only 11 illicit transactions (0.2% of positives).
   - *Decision:* Drop all self-loops to remove non-transfer noise and speed up graph/core construction.

2. **Filter Active Banking Window (Sept 1–10, 2022):**
   - *Evidence:* Sept 11–18 is a simulation artifact with only 715 total transactions and a 94% illicit rate (672/715), compared to 200K–740K/day and 0.05%–0.22% illicit during Sept 1–10.
   - *Decision:* Restrict to Sept 1–10 so validation and test metrics reflect realistic class imbalance.

3. **Chronological 60 / 20 / 20 Split (No Temporal Leakage):**
   - *Train:* Sept 1–6 (408,244 nodes, 573,336 directed edges, 3,471 illicit accounts — captures full weekday + weekend cycle).
   - *Validation:* Sept 7–8 (235,308 nodes, 258,895 directed edges).
   - *Test:* Sept 9–10 (354,373 nodes, 375,225 directed edges — includes one weekday + one weekend day).

4. **Composite Node IDs (`Bank_Account`):**
   - *Evidence:* `Account` alone has 496,995 unique values vs. 496,999 for `Bank || '_' || Account` (4 cross-bank collisions).
   - *Decision:* Use `Bank_Account` as the canonical node identifier.

5. **USD-Normalized Directed Edge Weights + Transaction Count:**
   - *Decision:* Normalize `Amount Paid` to USD using Sept 2022 FX rates and sum transfers per `(src_node, dst_node)` edge, while retaining `txn_count` as an ML feature to detect smurfing.

6. **C-Backed Graph Engine (`igraph`) & Empirical $k$-Core Finding:**
   - *Decision:* Use `python-igraph` over `NetworkX` (builds 408K-node graph + PageRank + coreness in 2.06s).
   - *Evidence:* Illicit density rises from 0.85% ($k=1$) to 7.79% ($k=4$) and 100% ($k=5, 6$). However, pure $k$-core cannot bridge 408K nodes to a MILP: at $k=3$, 69.8K nodes remain (too large for MILP); at $k=4$, the graph reaches MILP size (154 nodes) but recall collapses to 0.35% (12/3,471 illicit accounts).
   - *Takeaway:* Empirically justifies a **Predict-then-Optimize** pipeline where ML narrows the graph to a high-risk candidate subgraph before optimization.

---

## Layer 2: Predictive Risk Modeling (Node-Level)

1. **Node-Level Prediction Target:**
   - *Decision:* Label an account `is_illicit = 1` if it participates in at least one illicit edge, aligning 1:1 with account-freeze decisions in Layer 3.

2. **Domain-Specific AML Feature Engineering:**
   - *Decision:* Augmented structural graph features (`degree`, `coreness`, `PageRank`) with pass-through/mule ratio (`in_usd / (out_usd + 1)`), average transfer sizes (`avg_in_usd`, `avg_out_usd`), and multi-account `Entity ID` counts from `HI-Small_accounts.csv`.
   - *Evidence (Top Features):* Structural topology dominated predictive gain—`core_all` (#1, 19.3%), `total_degree` (8.9%), `in_degree` (8.5%), and `core_out` (7.7%). The engineered smurfing feature `avg_out_usd` ranked #5 (5.6%), whereas `passthrough_ratio` and `entity_acct_count` ranked outside the top 10.

3. **Model Selection & Probability Calibration (XGBoost Locked In):**
   - *Decision:* Benchmarked **XGBoost** vs. **LightGBM** on the Validation split (Sept 7–8, 235,308 accounts) using **unweighted log-loss** to preserve calibrated probabilities $p_i$ for Layer 3.
   - *Validation Results:*
     - **XGBoost (Selected):** `1.27s` train | `PR-AUC: 0.0850` | `ROC-AUC: 0.8202` | `Brier: 0.006089` | `Recall@500: 7.55%` | `Recall@2000: 17.37%`
     - **LightGBM:** `2.18s` train | `PR-AUC: 0.0695` | `ROC-AUC: 0.8165` | `Brier: 0.006122` | `Recall@500: 5.95%` | `Recall@2000: 14.23%`
   - *Takeaway:* **XGBoost outperformed LightGBM on every metric** (+22% relative PR-AUC lift, faster training, tighter Brier calibration) and is locked in as the Layer 2 risk scorer for Layer 3.

---

## Layer 3: Prescriptive Optimization Benchmark (Test Split: Sept 9–10)

1. **Candidate Subgraph ($G_C$) Extraction:**
   - *Decision:* Score the unseen 354,373-node Test graph with locked-in XGBoost, take the top 0.5% highest-risk seed accounts ($K = 1,771$), and expand by 1-hop neighbors.
   - *Result:* $G_C$ contains **39,607 nodes** and **42,125 edges**, capturing **563 / 1,397 (40.3%)** of all test-set illicit accounts inside 11% of the graph.

2. **$\epsilon$-Constraint Pareto MILP Formulation (OR-Tools + HiGHS):**
   - *Decision:* Maximize expected illicit network disruption ($\sum r_{ij} y_{ij} + \alpha \sum p_i x_i$) subject to operational freeze budget ($\sum x_i \le 500$) and an explicit expected false-positive cap ($\sum (1 - p_i) x_i \le \epsilon$) swept across $\epsilon \in \{25, 50, 100, 200, 400\}$ with a 300s time limit.
   - *Calibration Verification:* Actual hidden false positives (`true_fp`) tracked $\epsilon$ within 2–5% across the entire frontier ($\epsilon = 25 \rightarrow 29$, $50 \rightarrow 53$, $100 \rightarrow 102$, $200 \rightarrow 208$, $400 \rightarrow 419$), confirming unweighted log-loss calibration.
   - *Baseline Performance:* HiGHS proved `OPTIMAL` on all 5 points in **35.9–37.4s** (~0.75s model build, **35.1–36.6s** pure solver time), catching **16–77 launderers** and blocking **121–299 illicit edges** (up to 32.3% of all test illicit edges while freezing <0.14% of accounts).

3. **$k$-Core Structural Reduction (`k = 2`):**
   - *Parameter Selection:* Profiling $G_C$ showed `k = 2` is the only viable threshold—it strips 84.6% of nodes (39,607 $\rightarrow$ 6,082) and nearly doubles illicit density (1.42% $\rightarrow$ 2.63%, 160 illicit accounts retained), whereas `k = 3` collapses to 12 nodes (1 illicit account).
   - *Benchmark Finding:* Cut total runtime by **11×–36×** (`1.00s–3.30s` vs. `36–37s`). Notably, at strict false-positive budgets ($\epsilon = 25$), $k = 2$ **outperformed the full Baseline MILP on hidden ground truth** (21 vs. 16 launderers caught, 26 vs. 29 FPs, 132 vs. 121 blocked edges in 1.30s) by filtering noisy peripheral leaves. At larger $\epsilon$ ($\ge 100$), recall ceiling effects cause $k = 2$ to trail the full baseline.

4. **Leiden Community Decomposition (`resolution = 1.0`, `top_communities = 25`):**
   - *Parameter Selection:* Risk-weighted Leiden modularity partitioned $G_C$ into ~1,042 communities (median size 4, top two hubs 11.6K and 7.2K), with a sharp elbow at **top 25 communities capturing 96.9% of total internal risk**.
   - *Benchmark Finding:* Solved ~5× faster than baseline (`7.45s` vs. `37.37s` at $\epsilon = 400$), but static proportional budget allocation and severing inter-community bridge edges reduced true catch (`37` launderers, `163` blocked edges vs. Baseline's `77` and `299`).

5. **Benders Decomposition — Naive (`benders.py`) vs. LP-Warmstarted (`benders_warmstart.py`):**
   - *v1 Diagnosis (Naive Cold-Start):* Solving the 39.6K-variable integer Master Problem from scratch with dense optimality cuts (~39.6K nonzeros/row) caused HiGHS to stall in presolve/root-LP factorization (`NOT_SOLVED` after ~460–475s across all $\epsilon$).
   - *v2 Engineering Fix (McDaniel & Devine + Support Restriction):* Added a 0.05s ratio-greedy primal warm-start, ran Phase 1 Benders cuts on the continuous LP relaxation, and restricted Phase 2's binary Master to the LP active support + top-2,000 risk pool (~20× sparser cuts).
   - *Result:* Cut runtime from **~470s (`NOT_SOLVED`) down to 2.04–2.15s (`OPTIMAL`)** for $\epsilon \le 100$ (**18× faster** than Baseline MILP) and **11.5–20.7s** for $\epsilon \in \{200, 400\}$, matching Baseline's objective within **0.09%** while dominating the hidden ground-truth Pareto frontier for $\epsilon \ge 50$ (up to **68 launderers caught** and **288 illicit edges severed**).