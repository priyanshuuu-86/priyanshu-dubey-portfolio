"""Small committed EDA tables so the dashboard can run without the raw data."""
from __future__ import annotations

import pandas as pd

from config import DATA_PROCESSED, TABLES


def write_eda_tables() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(DATA_PROCESSED / "train_base.parquet")
    o = train.loc[(train["Open"] == 1) & (train["Sales"] > 0)].copy()

    # Daily mean per open store (for the overview time-series)
    daily = train.loc[train["Open"] == 1].groupby("Date").agg(
        mean_sales_open=("Sales", "mean"), open_stores=("Store", "nunique"),
    ).reset_index()
    daily["Date"] = daily["Date"].dt.strftime("%Y-%m-%d")
    daily.round(1).to_csv(TABLES / "eda_daily.csv", index=False)

    # Day of week × promo
    dow = o.groupby(["DayOfWeek", "Promo"])["Sales"].agg(["mean", "median", "size"]).reset_index()
    dow.columns = ["DayOfWeek", "Promo", "mean_sales", "median_sales", "n"]
    dow.round(1).to_csv(TABLES / "eda_day_of_week.csv", index=False)

    # Month
    month = o.groupby("Month")["Sales"].agg(["mean", "median", "size"]).reset_index()
    month.columns = ["Month", "mean_sales", "median_sales", "n"]
    month.round(1).to_csv(TABLES / "eda_month.csv", index=False)

    # Events
    rows = []
    for dim, col in [("State holiday", "StateHoliday"), ("School holiday", "SchoolHoliday")]:
        g = o.groupby(col)["Sales"].agg(["mean", "size"]).reset_index()
        for _, r in g.iterrows():
            rows.append({"dimension": dim, "segment": str(r[col]), "mean_sales": round(float(r["mean"]), 1), "n": int(r["size"])})
    pd.DataFrame(rows).to_csv(TABLES / "eda_events.csv", index=False)

    # Store summary
    store = o.groupby("Store").agg(
        mean_sales_open=("Sales", "mean"), total_sales=("Sales", "sum"), open_days=("Open", "size"),
        StoreType=("StoreType", "first"), Assortment=("Assortment", "first"),
        CompetitionDistance=("CompetitionDistance", "first"), Promo2=("Promo2", "first"),
    ).reset_index()
    store["promo_share_pct"] = (100 * o.groupby("Store")["Promo"].mean().values).round(1)
    store.round(1).to_csv(TABLES / "eda_store_summary.csv", index=False)


if __name__ == "__main__":
    write_eda_tables()
    print("EDA tables written to", TABLES)
