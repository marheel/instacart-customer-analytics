SELECT department, sum(items) AS items, sum(repeats) AS repeats,
       1.0 * sum(items) / (SELECT sum(items) FROM product_totals) AS item_share,
       1.0 * sum(repeats) / sum(items) AS repeat_share
FROM product_totals GROUP BY department ORDER BY items DESC;
