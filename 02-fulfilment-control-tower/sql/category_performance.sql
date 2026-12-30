-- Category operations & experience scorecard (dominant category per delivered order).
WITH base AS (
    SELECT *
    FROM orders_enriched
    WHERE is_delivered
      AND order_delivered_customer_date IS NOT NULL
      AND dominant_category IS NOT NULL
)
SELECT
    dominant_category AS category,
    COUNT(*) AS delivered_orders,
    ROUND(SUM(payment_value), 2) AS delivered_gmv,
    ROUND(AVG(payment_value), 2) AS avg_order_value,
    ROUND(AVG(price_total), 2) AS avg_item_price,
    ROUND(AVG(freight_total), 2) AS avg_freight,
    ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
    ROUND(100 * AVG(is_late), 2) AS late_rate_pct,
    ROUND(AVG(review_score), 2) AS avg_review,
    ROUND(100 * AVG(CASE WHEN review_score = 1 THEN 1.0 WHEN review_score IS NULL THEN NULL ELSE 0.0 END), 2) AS one_star_rate_pct,
    ROUND(100 * AVG(CAST(handoff_late AS INT)), 2) AS handoff_late_rate_pct,
    ROUND(AVG(handoff_days), 2) AS avg_handoff_days,
    ROUND(AVG(transit_days), 2) AS avg_transit_days
FROM base
GROUP BY 1
HAVING COUNT(*) >= 100
ORDER BY delivered_orders DESC;
