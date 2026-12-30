-- Monthly order volume, GMV, delivery speed, SLA breach rate and customer experience.
-- Window: complete months with meaningful volume (Jan 2017 – Aug 2018).
-- 2016 has only 3 sparse months (267 orders) and Sept/Oct 2018 are partial.
WITH base AS (
    SELECT *
    FROM orders_enriched
    WHERE order_month BETWEEN '2017-01' AND '2018-08'
),
monthly AS (
    SELECT
        order_month AS month,
        COUNT(*) AS orders,
        COUNT(*) FILTER (WHERE is_delivered) AS delivered_orders,
        COUNT(*) FILTER (WHERE NOT is_delivered) AS non_delivered_orders,
        SUM(payment_value) AS gmv,
        SUM(payment_value) FILTER (WHERE is_delivered) AS delivered_gmv,
        AVG(delivery_days) FILTER (WHERE is_delivered) AS avg_delivery_days,
        AVG(estimate_days) FILTER (WHERE is_delivered) AS avg_promised_days,
        AVG(is_late) FILTER (
            WHERE is_delivered AND order_delivered_customer_date IS NOT NULL
        ) * 100 AS late_rate_pct,
        AVG(CAST(handoff_late AS INT)) FILTER (WHERE is_delivered) * 100 AS handoff_late_rate_pct,
        AVG(review_score) FILTER (WHERE is_delivered) AS avg_review
    FROM base
    GROUP BY 1
)
SELECT
    month,
    orders,
    delivered_orders,
    non_delivered_orders,
    ROUND(gmv, 2) AS gmv,
    ROUND(delivered_gmv, 2) AS delivered_gmv,
    ROUND(avg_delivery_days, 2) AS avg_delivery_days,
    ROUND(avg_promised_days, 2) AS avg_promised_days,
    ROUND(late_rate_pct, 2) AS late_rate_pct,
    ROUND(handoff_late_rate_pct, 2) AS handoff_late_rate_pct,
    ROUND(avg_review, 2) AS avg_review,
    ROUND(
        100 * (delivered_gmv / NULLIF(LAG(delivered_gmv) OVER (ORDER BY month), 0) - 1), 1
    ) AS gmv_mom_growth_pct
FROM monthly
ORDER BY month;
