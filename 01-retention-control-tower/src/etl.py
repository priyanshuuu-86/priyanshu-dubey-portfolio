"""ETL for UCI Online Retail II -> clean sales tables + data quality report.

Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
DOI: https://doi.org/10.24432/C5CG6D

Run:
    python src/etl.py
"""
from __future__ import annotations

import json
import time

import pandas as pd

from config import DATA_PROCESSED, RAW_XLSX, SHEETS

RAW_COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country",
]


def load_raw() -> pd.DataFrame:
    frames = []
    for sheet in SHEETS:
        df = pd.read_excel(RAW_XLSX, sheet_name=sheet)
        df["source_sheet"] = sheet
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.columns = [
        "invoice", "stock_code", "description", "quantity",
        "invoice_date", "price", "customer_id", "country", "source_sheet",
    ]
    return df


def run() -> dict:
    t0 = time.time()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    raw_rows = len(df)
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["country"] = df["country"].astype(str).str.strip()
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["revenue"] = (df["quantity"] * df["price"]).round(2)

    # ---- Quality filters (applied in a documented order) ----------------
    # 1) Exact duplicate rows: identical business fields = one line item.
    dedup_cols = [
        "invoice", "stock_code", "quantity", "invoice_date",
        "price", "customer_id", "country",
    ]
    before = len(df)
    df = df.drop_duplicates(subset=dedup_cols, keep="first").copy()
    duplicates_removed = before - len(df)

    # 2) Cancellations (invoice starts with C) and bad-debt adjustments (A).
    cancelled = df["invoice"].str.upper().str.startswith(("C", "A"))
    cancelled_removed = int(cancelled.sum())
    df = df.loc[~cancelled].copy()

    # 3) Returns / stock write-offs (quantity <= 0) — not sales.
    nonpositive_qty = df["quantity"] <= 0
    nonpositive_qty_removed = int(nonpositive_qty.sum())
    df = df.loc[~nonpositive_qty].copy()

    # 4) Zero/negative price lines — freebies, errors, accounting entries.
    nonpositive_price = df["price"] <= 0
    nonpositive_price_removed = int(nonpositive_price.sum())
    df = df.loc[~nonpositive_price].copy()

    # Customer IDs arrive as floats because of missing values.
    df["customer_id"] = df["customer_id"].astype("Int64")
    df["is_product"] = df["stock_code"].str.match(r"^\d").fillna(False)
    df["year_month"] = df["invoice_date"].dt.to_period("M").astype(str)

    valid_rows = len(df)
    valid_revenue = float(df["revenue"].sum())

    # ---- Customer-identified subset (for RFM / cohorts) ----------------
    missing_customer_rows = int(df["customer_id"].isna().sum())
    missing_customer_revenue = float(df.loc[df["customer_id"].isna(), "revenue"].sum())
    customers = df.dropna(subset=["customer_id"]).copy()
    customers["customer_id"] = customers["customer_id"].astype("int64")

    # Parquet: fast to read, compact, not committed to GitHub (see .gitignore).
    df.to_parquet(DATA_PROCESSED / "valid_sales.parquet", index=False)
    customers.to_parquet(DATA_PROCESSED / "customer_sales.parquet", index=False)

    report = {
        "source": "UCI Online Retail II (DOI 10.24432/C5CG6D)",
        "sheets": SHEETS,
        "date_min": str(df["invoice_date"].min()),
        "date_max": str(df["invoice_date"].max()),
        "raw_rows": int(raw_rows),
        "duplicates_removed": int(duplicates_removed),
        "cancelled_invoice_rows_removed": cancelled_removed,
        "nonpositive_quantity_rows_removed": nonpositive_qty_removed,
        "nonpositive_price_rows_removed": nonpositive_price_removed,
        "valid_sales_rows": int(valid_rows),
        "valid_sales_revenue_gbp": round(valid_revenue, 2),
        "unique_invoices_valid": int(df["invoice"].nunique()),
        "unique_products_valid": int(df["stock_code"].nunique()),
        "missing_customer_rows": missing_customer_rows,
        "missing_customer_revenue_gbp": round(missing_customer_revenue, 2),
        "missing_customer_revenue_share_pct": round(
            100 * missing_customer_revenue / valid_revenue, 2
        ),
        "customer_sales_rows": int(len(customers)),
        "customer_sales_revenue_gbp": round(float(customers["revenue"].sum()), 2),
        "unique_customers": int(customers["customer_id"].nunique()),
        "unique_customer_invoices": int(customers["invoice"].nunique()),
        "countries": int(customers["country"].nunique()),
        "run_seconds": round(time.time() - t0, 1),
    }
    with open(DATA_PROCESSED / "data_quality.json", "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
