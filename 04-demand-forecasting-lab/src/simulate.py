"""Inventory simulator for the demand-forecasting lab.

Translates daily sales forecasts into a periodic-review, order-up-to (R, S) replenishment policy
simulated over actual demand, and reports the cost of holding stock vs the margin lost to stockouts.

Model
-----
Forecast error per store-day:   e = actual − forecast
Safety stock (periodic review): SS = z(service_level) × sigma × sqrt(R + L)
Order-up-to level:              S  = sum(forecast over next R + L days) + SS
Order at review day t:          qty = max(0, S − inventory_position)
Demand is met from on-hand stock; unmet demand is lost (stockout cost = margin × lost sales).
Holding cost accrues on end-of-day inventory: holding_rate_daily × inventory value.

All values are in the sales-value units of the dataset (anonymised currency).
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd


def _store_sigma(val: pd.DataFrame) -> tuple[pd.Series, float, pd.Series]:
    """Store-level RMSE of forecast errors, shrunk toward the global RMSE (empirical Bayes)."""
    open_rows = val.loc[val["Open"] == 1, ["Store", "Sales", "Forecast"]].copy()
    open_rows["sq_err"] = (open_rows["Sales"] - open_rows["Forecast"]) ** 2
    g = open_rows.groupby("Store")["sq_err"].agg(["mean", "size"])
    global_mse = float(open_rows["sq_err"].mean())
    k = 10.0
    shrunk_mse = (g["size"] * g["mean"] + k * global_mse) / (g["size"] + k)
    sigma = np.sqrt(shrunk_mse.clip(lower=1e-6))
    return sigma, global_mse, g["size"]


def simulate_inventory(
    val: pd.DataFrame,
    service_level: float = 0.95,
    lead_time_days: int = 7,
    review_period_days: int = 7,
    holding_rate_daily: float = 0.0005,
    margin: float = 0.25,
) -> tuple[dict, pd.DataFrame]:
    """Simulate a periodic-review order-up-to policy across all stores.

    Parameters
    ----------
    val : DataFrame with columns Store, Date, Open, Sales (actual, 0 when closed), Forecast (0 when closed)
    service_level : cycle service level target (0–1)
    lead_time_days : supplier lead time in calendar days
    review_period_days : order review interval in calendar days
    holding_rate_daily : holding cost per unit of inventory value per day
    margin : gross margin as a share of sales (used for stockout cost and contribution)
    """
    z = NormalDist().inv_cdf(min(max(service_level, 0.50), 0.999))
    R = int(max(1, review_period_days))
    L = int(max(1, lead_time_days))  # orders placed at end of day t arrive at start of day t + L

    sigma, global_mse, counts = _store_sigma(val)
    dates = sorted(val["Date"].unique())
    T = len(dates)
    date_to_idx = {d: i for i, d in enumerate(dates)}

    per_store = []
    for store, g in val.groupby("Store", sort=True):
        g = g.sort_values("Date")
        fc = np.zeros(T)
        ac = np.zeros(T)
        op = np.zeros(T)
        idx = g["Date"].map(date_to_idx).to_numpy()
        fc[idx] = g["Forecast"].to_numpy()
        ac[idx] = g["Sales"].to_numpy()
        op[idx] = g["Open"].to_numpy()

        sig = float(sigma.get(store, np.sqrt(global_mse)))
        offset = int(store) % R  # stagger review days across stores

        # Steady-state start: on-hand covers demand over the next (R + L) days plus safety stock
        inv = fc[: min(T, R + L)].sum() + z * sig * np.sqrt(R + L)
        pipeline = np.zeros(T + L + 2)
        lost_total = 0.0
        demand_total = 0.0
        fulfilled_total = 0.0
        stockout_days = 0
        open_days = 0
        inv_sum = 0.0
        orders = 0
        peak_inv = inv

        for t in range(T):
            # 1) receive any order arriving today
            inv += pipeline[t]

            # 2) meet today's demand (closed days have zero demand)
            d = ac[t] if op[t] == 1 else 0.0
            if op[t] == 1:
                open_days += 1
                demand_total += d
                fulfilled = min(inv, d)
                lost = d - fulfilled
                if lost > 1e-9:
                    stockout_days += 1
                    lost_total += lost
                inv = max(inv - fulfilled, 0.0)
                fulfilled_total += fulfilled

            # 3) end-of-day review: order up to cover the next (R + L) days from the next day
            if t % R == offset:
                position = inv + pipeline[t + 1: t + L + 1].sum()
                horizon = fc[t + 1: min(T, t + R + L + 1)].sum()
                S = horizon + z * sig * np.sqrt(R + L)
                qty = max(0.0, S - position)
                if qty > 0:
                    pipeline[t + L] += qty
                    orders += 1

            peak_inv = max(peak_inv, inv + pipeline[t + 1: t + L + 1].sum())
            inv_sum += inv

        holding = holding_rate_daily * inv_sum
        demand_safe = max(demand_total, 1e-9)
        per_store.append({
            "Store": int(store),
            "open_days": int(open_days),
            "demand": demand_total,
            "fulfilled": fulfilled_total,
            "lost_sales": lost_total,
            "fill_rate_pct": 100 * fulfilled_total / demand_safe,
            "stockout_days_pct": 100 * stockout_days / max(open_days, 1),
            "avg_inventory": inv_sum / T,
            "peak_inventory": peak_inv,
            "avg_inventory_days": (inv_sum / T) / max(demand_safe / max(open_days, 1), 1e-9),
            "holding_cost": holding,
            "lost_margin": margin * lost_total,
            "gross_margin": margin * fulfilled_total,
            "net_contribution": margin * fulfilled_total - holding,
            "orders": int(orders),
            "sigma": sig,
        })

    ps = pd.DataFrame(per_store)
    demand = float(ps["demand"].sum())
    summary = {
        "service_level_target_pct": round(100 * service_level, 2),
        "z_value": round(z, 3),
        "lead_time_days": L,
        "review_period_days": R,
        "holding_rate_daily_pct": round(100 * holding_rate_daily, 3),
        "margin_pct": round(100 * margin, 1),
        "stores": int(len(ps)),
        "demand": demand,
        "fulfilled": float(ps["fulfilled"].sum()),
        "lost_sales": float(ps["lost_sales"].sum()),
        "fill_rate_pct": round(100 * float(ps["fulfilled"].sum()) / max(demand, 1e-9), 2),
        "stockout_days_pct": round(100 * float((ps["stockout_days_pct"] / 100 * ps["open_days"]).sum()) / max(ps["open_days"].sum(), 1), 2),
        "avg_inventory_per_store": float(ps["avg_inventory"].mean()),
        "avg_inventory_days": float(ps["avg_inventory_days"].mean()),
        "holding_cost": float(ps["holding_cost"].sum()),
        "lost_margin": float(ps["lost_margin"].sum()),
        "gross_margin": float(ps["gross_margin"].sum()),
        "net_contribution": float(ps["net_contribution"].sum()),
        "holding_cost_pct_of_demand": round(100 * float(ps["holding_cost"].sum()) / max(demand, 1e-9), 2),
        "lost_margin_pct_of_demand": round(100 * float(ps["lost_margin"].sum()) / max(demand, 1e-9), 2),
        "net_contribution_pct_of_demand": round(100 * float(ps["net_contribution"].sum()) / max(demand, 1e-9), 2),
        "total_cost_pct_of_demand": round(100 * float(ps["holding_cost"].sum() + ps["lost_margin"].sum()) / max(demand, 1e-9), 2),
    }
    return summary, ps


def service_level_curve(
    val: pd.DataFrame,
    service_levels: list[float],
    lead_time_days: int = 7,
    review_period_days: int = 7,
    holding_rate_daily: float = 0.0005,
    margin: float = 0.25,
) -> pd.DataFrame:
    """Run the simulator across a grid of cycle service levels (for the trade-off chart)."""
    rows = []
    for sl in service_levels:
        s, _ = simulate_inventory(
            val, service_level=sl, lead_time_days=lead_time_days, review_period_days=review_period_days,
            holding_rate_daily=holding_rate_daily, margin=margin,
        )
        rows.append({
            "service_level_target_pct": s["service_level_target_pct"],
            "fill_rate_pct": s["fill_rate_pct"],
            "stockout_days_pct": s["stockout_days_pct"],
            "avg_inventory_per_store": s["avg_inventory_per_store"],
            "avg_inventory_days": s["avg_inventory_days"],
            "holding_cost_pct_of_demand": s["holding_cost_pct_of_demand"],
            "lost_margin_pct_of_demand": s["lost_margin_pct_of_demand"],
            "net_contribution_pct_of_demand": s["net_contribution_pct_of_demand"],
            "total_cost_pct_of_demand": s["total_cost_pct_of_demand"],
        })
    return pd.DataFrame(rows)
