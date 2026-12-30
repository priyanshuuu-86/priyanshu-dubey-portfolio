-- Seller scorecard: one row per seller, using the seller's orders (dominant seller per order).
WITH seller_state AS (
    SELECT seller_id, ANY_VALUE(seller_state) AS seller_state
    FROM items_enriched
    GROUP BY seller_id
)
SELECT
    o.dominant_seller_id AS seller_id,
    s.seller_state,
    COUNT(*) AS orders,
    ROUND(SUM(o.payment_value), 2) AS gmv,
    ROUND(AVG(o.payment_value), 2) AS avg_order_value,
    COUNT(*) FILTER (WHERE o.is_late = 1) AS late_orders,
    ROUND(100 * AVG(o.is_late), 2) AS late_rate_pct,
    ROUND(100 * AVG(CAST(o.handoff_late AS INT)), 2) AS handoff_late_rate_pct,
    ROUND(AVG(o.handoff_days), 2) AS avg_handoff_days,
    ROUND(AVG(o.transit_days), 2) AS avg_transit_days,
    ROUND(AVG(o.review_score), 2) AS avg_review,
    ROUND(100 * AVG(CASE WHEN o.review_score = 1 THEN 1.0 WHEN o.review_score IS NULL THEN NULL ELSE 0.0 END), 2) AS one_star_rate_pct
FROM orders_enriched o
LEFT JOIN seller_state s ON o.dominant_seller_id = s.seller_id
WHERE o.is_delivered
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.dominant_seller_id IS NOT NULL
GROUP BY 1, 2
ORDER BY orders DESC;
