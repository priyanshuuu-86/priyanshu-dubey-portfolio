"""ETL for the Olist Fulfilment & Customer Experience Control Tower.

Builds two analysis tables from the 8 raw Olist CSVs:
  - orders_enriched.parquet : one row per order (99,441)
  - items_enriched.parquet  : one row per order item (112,650)
and a data_quality.json audit file.

Run:
    python src/etl.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, DATA_RAW


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_RAW / name)


def _mode(s: pd.Series):
    s = s.dropna()
    return s.value_counts().index[0] if len(s) else np.nan


def main():
    t0 = time.time()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    quality: dict = {"source": "Olist Brazilian E-Commerce Public Dataset (Kaggle: olistbr/brazilian-ecommerce)"}

    orders = _read("olist_orders_dataset.csv")
    customers = _read("olist_customers_dataset.csv")
    items = _read("olist_order_items_dataset.csv")
    payments = _read("olist_order_payments_dataset.csv")
    reviews = _read("olist_order_reviews_dataset.csv")
    products = _read("olist_products_dataset.csv")
    sellers = _read("olist_sellers_dataset.csv")
    translation = _read("product_category_name_translation.csv")

    quality["raw_rows"] = {
        "orders": len(orders),
        "order_items": len(items),
        "payments": len(payments),
        "reviews": len(reviews),
        "customers": len(customers),
        "products": len(products),
        "sellers": len(sellers),
    }

    # ---- Timestamps -----------------------------------------------------
    ts_cols = [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ]
    for c in ts_cols:
        orders[c] = pd.to_datetime(orders[c])

    # ---- Reviews: one per order (latest answer wins) --------------------
    reviews["review_creation_date"] = pd.to_datetime(reviews["review_creation_date"])
    reviews["review_answer_timestamp"] = pd.to_datetime(reviews["review_answer_timestamp"])
    reviews_dedup = (
        reviews.sort_values("review_answer_timestamp")
        .drop_duplicates("order_id", keep="last")
        [["order_id", "review_score", "review_comment_message"]]
    )
    quality["review_rows_removed_as_duplicates"] = int(len(reviews) - len(reviews_dedup))

    # ---- Payments per order ---------------------------------------------
    pay = (
        payments.groupby("order_id")
        .agg(
            payment_value=("payment_value", "sum"),
            payment_installments=("payment_installments", "max"),
            payment_type=("payment_type", _mode),
            n_payments=("payment_sequential", "count"),
        )
        .reset_index()
    )

    # ---- Product / seller dimensions ------------------------------------
    products["product_category_name"] = products["product_category_name"].fillna("unknown")
    prod = products[["product_id", "product_category_name"]].merge(
        translation.rename(columns={"product_category_name": "product_category_name",
                                    "product_category_name_english": "category_en"}),
        on="product_category_name", how="left",
    )
    prod["category_en"] = prod["category_en"].fillna(prod["product_category_name"])

    it = items.copy()
    it["shipping_limit_date"] = pd.to_datetime(it["shipping_limit_date"])
    it = it.merge(prod[["product_id", "category_en"]], on="product_id", how="left")
    it = it.merge(
        sellers.rename(columns={"seller_id": "seller_id", "seller_state": "seller_state",
                                "seller_city": "seller_city"})[["seller_id", "seller_state", "seller_city"]],
        on="seller_id", how="left",
    )
    it["category_en"] = it["category_en"].fillna("unknown")
    it["item_revenue"] = it["price"] + it["freight_value"]
    quality["items_missing_category"] = int(it["category_en"].eq("unknown").sum())
    quality["items_missing_seller_state"] = int(it["seller_state"].isna().sum())

    # ---- Order-level item aggregates ------------------------------------
    # Dominant category = category with the largest price value in the order.
    cat_value = it.groupby(["order_id", "category_en"])["price"].sum().reset_index()
    dom_cat = (
        cat_value.sort_values(["order_id", "price"], ascending=[True, False])
        .drop_duplicates("order_id")
        .set_index("order_id")["category_en"]
    )
    dom_seller = (
        it.groupby(["order_id", "seller_id"])["price"].sum().reset_index()
        .sort_values(["order_id", "price"], ascending=[True, False])
        .drop_duplicates("order_id")
        .set_index("order_id")["seller_id"]
    )
    item_agg = (
        it.groupby("order_id")
        .agg(
            n_items=("order_item_id", "count"),
            n_sellers=("seller_id", "nunique"),
            product_ids=("product_id", "nunique"),
            price_total=("price", "sum"),
            freight_total=("freight_value", "sum"),
            shipping_limit_ts=("shipping_limit_date", "min"),
        )
        .reset_index()
    )
    item_agg["dominant_category"] = item_agg["order_id"].map(dom_cat)
    item_agg["dominant_seller_id"] = item_agg["order_id"].map(dom_seller)

    # ---- Orders enriched ------------------------------------------------
    df = orders.merge(
        customers[["customer_id", "customer_unique_id", "customer_state", "customer_city"]],
        on="customer_id", how="left",
    )
    df = df.merge(pay, on="order_id", how="left")
    df = df.merge(reviews_dedup, on="order_id", how="left")
    df = df.merge(item_agg, on="order_id", how="left")

    day = 86400.0
    df["order_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    df["delivery_days"] = (df["order_delivered_customer_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / day
    df["estimate_days"] = (df["order_estimated_delivery_date"].dt.normalize()
                           - df["order_purchase_timestamp"].dt.normalize()).dt.days
    df["approval_days"] = (df["order_approved_at"] - df["order_purchase_timestamp"]).dt.total_seconds() / day
    df["handoff_days"] = (df["order_delivered_carrier_date"] - df["order_approved_at"]).dt.total_seconds() / day
    df["transit_days"] = (df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]).dt.total_seconds() / day
    df["handoff_vs_limit_days"] = (df["order_delivered_carrier_date"]
                                   - df["shipping_limit_ts"]).dt.total_seconds() / day
    df["handoff_late"] = np.where(
        df["order_delivered_carrier_date"].notna() & df["shipping_limit_ts"].notna(),
        df["handoff_vs_limit_days"] > 0,
        np.nan,
    )
    df["delivered_date"] = df["order_delivered_customer_date"].dt.normalize()
    df["is_delivered"] = df["order_status"].eq("delivered")
    df["late_days"] = (df["delivered_date"] - df["order_estimated_delivery_date"].dt.normalize()).dt.days
    df["is_late"] = np.where(
        df["is_delivered"] & df["delivered_date"].notna(), df["late_days"] > 0, np.nan
    )
    df["delivered_within_estimate"] = df["is_late"].map({True: False, False: True})
    df["has_review"] = df["review_score"].notna()

    # ---- Data-quality checks --------------------------------------------
    delivered = df.loc[df["is_delivered"]]
    quality["delivered_orders"] = int(len(delivered))
    quality["delivered_missing_delivery_date"] = int(delivered["order_delivered_customer_date"].isna().sum())
    quality["negative_delivery_days"] = int((delivered["delivery_days"] < 0).sum())
    quality["negative_transit_days"] = int((delivered["transit_days"] < 0).sum())
    quality["delivered_missing_carrier_date"] = int(delivered["order_delivered_carrier_date"].isna().sum())
    quality["orders_without_items"] = int(df["n_items"].isna().sum())
    quality["orders_without_payment"] = int(df["payment_value"].isna().sum())
    quality["orders_with_review"] = int(df["has_review"].sum())
    quality["review_coverage_pct"] = round(100 * df["has_review"].mean(), 1)
    quality["status_counts"] = {str(k): int(v) for k, v in df["order_status"].value_counts().items()}
    quality["date_min"] = str(df["order_purchase_timestamp"].min())
    quality["date_max"] = str(df["order_purchase_timestamp"].max())
    quality["late_orders"] = int((delivered["is_late"] == 1).sum())
    quality["late_rate_pct"] = round(100 * delivered["is_late"].mean(), 2)
    quality["handoff_late_rate_pct"] = round(100 * delivered["handoff_late"].mean(), 2)
    quality["avg_delivery_days"] = round(float(delivered["delivery_days"].mean()), 2)
    quality["avg_estimate_days"] = round(float(delivered["estimate_days"].mean()), 2)
    quality["gmv_delivered_gbp_like_brl"] = round(float(delivered["payment_value"].sum()), 2)
    quality["gmv_all_orders"] = round(float(df["payment_value"].sum()), 2)

    # Keep only what we need
    order_cols = [
        "order_id", "customer_id", "customer_unique_id", "order_status", "order_month",
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date", "shipping_limit_ts",
        "customer_state", "customer_city", "payment_value", "payment_installments", "payment_type",
        "review_score", "has_review", "n_items", "n_sellers", "price_total", "freight_total",
        "dominant_category", "dominant_seller_id", "is_delivered", "delivery_days", "estimate_days",
        "approval_days", "handoff_days", "transit_days", "handoff_vs_limit_days", "handoff_late",
        "late_days", "is_late",
    ]
    orders_out = df[order_cols].copy()
    orders_out.to_parquet(DATA_PROCESSED / "orders_enriched.parquet", index=False)

    items_out = it[[
        "order_id", "order_item_id", "product_id", "seller_id", "seller_state", "seller_city",
        "category_en", "price", "freight_value", "item_revenue", "shipping_limit_date",
    ]].copy()
    items_out.to_parquet(DATA_PROCESSED / "items_enriched.parquet", index=False)

    quality["run_seconds"] = round(time.time() - t0, 1)
    with open(DATA_PROCESSED / "data_quality.json", "w") as f:
        json.dump(quality, f, indent=2)

    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
