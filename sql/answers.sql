-- Q01 • Delivered orders across all 16 weeks (after cleaning)
SELECT COUNT(*) AS delivered_orders
FROM facts;

-- Q02 • Net GMV (GMV minus refunds) by city since launch, ranked
SELECT city, ROUND(SUM(gmv - refund_amount), 2) AS net_gmv
FROM post
GROUP BY city
ORDER BY net_gmv DESC;

-- Q03 • Share of orders since launch that are night orders (%)
SELECT ROUND(100.0 * AVG(period = 'Night'), 4) AS night_share_pct
FROM post;

-- Q04 • Average order value (gross GMV) for night and day orders since launch
SELECT period, ROUND(AVG(gmv), 4) AS aov_inr
FROM post
GROUP BY period
ORDER BY period DESC;

-- Q05 • On-time delivery % (delivered <= promised minutes) since launch
SELECT period, ROUND(100.0 * AVG(on_time), 4) AS on_time_pct
FROM post
GROUP BY period
ORDER BY period DESC;

-- Q06 • Contribution margin per order (incl. store-nights with zero orders)
SELECT
    period,
    ROUND(AVG(net_revenue - rider_cost - packaging_cost - direct_store_cost - idle_store_cost), 4) AS cm_per_order_inr
FROM post
GROUP BY period
ORDER BY period DESC;

-- Q07 • City with the most negative contribution margin per night order
SELECT city, ROUND(AVG(full_cm), 4) AS cm_per_night_order_inr
FROM post
WHERE period = 'Night'
GROUP BY city
ORDER BY cm_per_night_order_inr ASC
LIMIT 1;

-- Q08 • Night repeat rate (% of night buyers with 2+ night orders since launch)
WITH buyers AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM post
    WHERE period = 'Night'
    GROUP BY customer_id
)
SELECT ROUND(100.0 * AVG(night_orders >= 2), 4) AS night_repeat_rate_pct
FROM buyers;

-- Q09 • Refund rate (refunded GMV as % of gross GMV) since launch
SELECT period, ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 4) AS refund_rate_pct
FROM post
GROUP BY period
ORDER BY period DESC;

-- Q10 • Duplicate order rows removed during cleaning
SELECT duplicates AS duplicate_order_rows_removed
FROM audit;

-- Q11 • Raw rows with timestamps stamped in UTC (legacy_pos)
SELECT utc AS utc_raw_rows
FROM audit;

-- Q12 • Experiment: night orders per assigned user and relative % lift
WITH rates AS (
    SELECT
        post.experiment_group AS arm,
        1.0 * COUNT(*) / arms.users AS orders_per_user
    FROM post
    JOIN arms ON post.experiment_group = arms.arm
    WHERE period = 'Night'
    GROUP BY post.experiment_group, arms.users
)
SELECT
    ROUND(t.orders_per_user, 6) AS free_delivery,
    ROUND(c.orders_per_user, 6) AS control,
    ROUND(100.0 * (t.orders_per_user / c.orders_per_user - 1.0), 4) AS lift_pct
FROM rates t
CROSS JOIN rates c
WHERE t.arm = 'free_delivery'
  AND c.arm = 'control';
