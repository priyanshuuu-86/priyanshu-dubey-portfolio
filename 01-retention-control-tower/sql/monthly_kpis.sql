-- Monthly revenue, orders, active customers, AOV and MoM growth.
-- Only complete months are included: Dec 2011 has just 9 days of data.
WITH monthly AS (
    SELECT
        strftime(invoice_date, '%Y-%m') AS month,
        SUM(revenue) AS revenue,
        COUNT(DISTINCT invoice) AS orders,
        COUNT(DISTINCT customer_id) AS active_customers
    FROM customer_sales
    WHERE invoice_date < TIMESTAMP '2011-12-01'
    GROUP BY 1
)
SELECT
    month,
    ROUND(revenue, 2) AS revenue,
    orders,
    active_customers,
    ROUND(revenue / NULLIF(orders, 0), 2) AS aov,
    ROUND(revenue / NULLIF(active_customers, 0), 2) AS revenue_per_customer,
    ROUND(
        100 * (revenue / LAG(revenue) OVER (ORDER BY month) - 1), 1
    ) AS mom_growth_pct
FROM monthly
ORDER BY month;
