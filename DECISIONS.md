# Engineering & Modeling Decisions

## Layer 1: Data Ingestion & Graph Construction (`HI-Small`)

1. **Drop Self-Loops (`From Bank == To Bank` and `Account == Account_1`):**
   - *Evidence:* 591,212 rows (~11.6% of dataset) are self-loops (`Reinvestment`), containing only 11 illicit transactions (0.2% of positives).
   - *Decision:* Drop all self-loops to remove non-transfer noise and speed up graph/core construction.

2. **Filter Active Banking Window (Sept 1–10, 2022):**
   - *Evidence:* Sept 11–18 is a simulation artifact with only 715 total transactions and a 94% illicit rate (672/715), compared to 200K–740K/day and 0.05%–0.22% illicit during Sept 1–10.
   - *Decision:* Restrict to Sept 1–10 so validation and test metrics reflect realistic class imbalance.

3. **Chronological 60 / 20 / 20 Split (No Temporal Leakage):**
   - *Train:* Sept 1–6 (~2.70M txns, ~2,524 illicit — captures full weekday + weekend cycle).
   - *Validation:* Sept 7–8 (~945K txns, ~1,036 illicit).
   - *Test:* Sept 9–10 (~845K txns, ~954 illicit — includes one weekday + one weekend day).

4. **Composite Node IDs (`Bank_Account`):**
   - *Evidence:* `Account` alone has 496,995 unique values vs. 496,999 for `Bank || '_' || Account` (4 cross-bank collisions).
   - *Decision:* Use `Bank_Account` as the canonical node identifier.

5. **USD-Normalized Directed Edge Weights + Transaction Count:**
   - *Decision:* Normalize `Amount Paid` to USD using Sept 2022 FX rates and sum transfers per `(src_node, dst_node)` edge, while retaining `txn_count` as an ML feature to detect smurfing.