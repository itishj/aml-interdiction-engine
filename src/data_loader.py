from pathlib import Path
import duckdb
import pandas as pd

# Approximate Sept 2022 USD exchange rates (1 unit of currency -> USD)
FX_TO_USD = {
    "US Dollar": 1.00,
    "Euro": 1.00,
    "UK Pound": 1.15,
    "Swiss Franc": 1.02,
    "Canadian Dollar": 0.76,
    "Australian Dollar": 0.68,
    "Yuan": 0.14,
    "Yen": 0.0070,
    "Rupee": 0.0125,
    "Ruble": 0.0165,
    "Mexican Peso": 0.050,
    "Brazil Real": 0.19,
    "Saudi Riyal": 0.27,
    "Shekel": 0.29,
    "Bitcoin": 20000.0,
}

SPLIT_DATES = {
    "train": ("2022-09-01", "2022-09-07"),  # Sept 1–6
    "val":   ("2022-09-07", "2022-09-09"),  # Sept 7–8
    "test":  ("2022-09-09", "2022-09-11"),  # Sept 9–10
}


def _register_fx_table(con: duckdb.DuckDBPyConnection) -> None:
    fx_df = pd.DataFrame(list(FX_TO_USD.items()), columns=["currency", "usd_rate"])
    con.register("fx_rates", fx_df)


def verify_currencies(csv_path: str | Path) -> None:
    """Raise an error if the CSV contains any currency missing from FX_TO_USD."""
    con = duckdb.connect()
    found = {
        row[0]
        for row in con.sql(
            f'SELECT DISTINCT "Payment Currency" FROM \'{csv_path}\''
        ).fetchall()
    }
    missing = found - set(FX_TO_USD.keys())
    if missing:
        raise ValueError(f"Unmapped currencies found in CSV: {sorted(missing)}")


def load_edge_list(
    csv_path: str | Path,
    split: str,
) -> pd.DataFrame:
    """
    Load aggregated directed edges for a given chronological split ('train', 'val', 'test').
    Drops self-loops, builds Bank_Account node IDs, and converts amounts to USD.
    """
    if split not in SPLIT_DATES:
        raise ValueError(f"split must be one of {list(SPLIT_DATES.keys())}, got '{split}'")

    start_date, end_date = SPLIT_DATES[split]
    con = duckdb.connect()
    _register_fx_table(con)

    query = f"""
        SELECT
            ("From Bank" || '_' || "Account") AS src_node,
            ("To Bank"   || '_' || "Account_1") AS dst_node,
            SUM("Amount Paid" * fx.usd_rate) AS total_usd,
            COUNT(*) AS txn_count,
            SUM("Is Laundering") AS illicit_txns,
            MAX("Is Laundering") AS has_illicit
        FROM '{csv_path}' AS t
        JOIN fx_rates AS fx
          ON t."Payment Currency" = fx.currency
        WHERE NOT (t."From Bank" = t."To Bank" AND t."Account" = t."Account_1")
          AND t."Timestamp" >= TIMESTAMP '{start_date}'
          AND t."Timestamp" <  TIMESTAMP '{end_date}'
        GROUP BY 1, 2
    """
    return con.sql(query).df()