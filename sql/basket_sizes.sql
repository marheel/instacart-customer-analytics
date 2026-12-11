WITH tagged AS (
    SELECT *, CASE WHEN items <= 5 THEN 1 WHEN items <= 10 THEN 2
                   WHEN items <= 20 THEN 3 ELSE 4 END AS tier
    FROM prior_baskets
)
SELECT tier, count(*) AS orders, sum(items) AS items, sum(repeats) AS repeats,
       avg(1.0 * repeats / items) AS mean_basket_repeat_share,
       sum(CASE WHEN repeats = 0 THEN 1 ELSE 0 END) AS all_new_orders,
       sum(CASE WHEN repeats = items THEN 1 ELSE 0 END) AS all_repeat_orders
FROM tagged GROUP BY tier ORDER BY tier;
