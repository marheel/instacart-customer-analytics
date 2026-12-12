-- One row per user with a labeled next order. History is measured before that order.
WITH cohort AS (
    SELECT *, CASE WHEN history_orders <= 5 THEN 1 WHEN history_orders <= 10 THEN 2
                   WHEN history_orders <= 20 THEN 3 ELSE 4 END AS tier
    FROM next_baskets
)
SELECT tier, count(*) AS users, sum(items) AS next_items, sum(repeats) AS next_repeats,
       avg(items) AS mean_basket_size, avg(gap_days) AS mean_last_gap_days,
       avg(1.0 * repeats / items) AS mean_user_repeat_share,
       avg(1.0 * recent_repeats / items) AS last_three_repeat_share,
       1.0 * sum(repeats) / sum(items) AS item_weighted_repeat_share,
       avg(CASE WHEN repeats = items THEN 1.0 ELSE 0 END) AS all_repeat_basket_share
FROM cohort GROUP BY tier ORDER BY tier;
