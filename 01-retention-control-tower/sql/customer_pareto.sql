-- Customer revenue Pareto: rank customers by lifetime revenue and compute
-- cumulative revenue share to quantify concentration.
WITH customer_value AS (
    SELECT
        customer_id,
        ROUND(SUM(revenue), 2) AS lifetime_revenue,
        COUNT(DISTINCT invoice) AS lifetime_orders
    FROM customer_sales
    GROUP BY 1
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (ORDER BY lifetime_revenue DESC) AS revenue_rank,
        SUM(lifetime_revenue) OVER () AS total_revenue
    FROM customer_value
)
SELECT
    revenue_rank,
    customer_id,
    lifetime_revenue,
    lifetime_orders,
    ROUND(100 * SUM(lifetime_revenue) OVER (
        ORDER BY revenue_rank
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) / total_revenue, 2) AS cumulative_revenue_share_pct
FROM ranked
ORDER BY revenue_rank;
