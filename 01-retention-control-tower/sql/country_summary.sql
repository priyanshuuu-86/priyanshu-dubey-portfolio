-- Country-level revenue summary for identified customers.
SELECT
    country,
    COUNT(DISTINCT customer_id) AS customers,
    COUNT(DISTINCT invoice) AS orders,
    ROUND(SUM(revenue), 2) AS revenue,
    ROUND(SUM(revenue) / COUNT(DISTINCT invoice), 2) AS aov
FROM customer_sales
GROUP BY 1
ORDER BY revenue DESC;
