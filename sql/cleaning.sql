-- =============================================================================
-- Zippto Night Owl — Data Cleaning Logic (SQLite dialect)
-- Note: build.py executes equivalent vectorized cleaning in src/cleaning.py
-- and loads the reconciled tables (facts, post, audit, arms) into SQLite.
-- This script documents the canonical SQL cleaning transformation.
-- =============================================================================

-- 1. Standardize city spellings, convert legacy_pos UTC -> IST (+05:30),
--    and rank duplicate order_ids (preferring canonical 'app' rows).
WITH standardized AS (
    SELECT
        order_id,
        customer_id,
        store_id,
        rider_id,
        CASE LOWER(TRIM(city))
            WHEN 'bengaluru' THEN 'Bengaluru'
            WHEN 'bangalore' THEN 'Bengaluru'
            WHEN 'blr'       THEN 'Bengaluru'
            WHEN 'mumbai'    THEN 'Mumbai'
            WHEN 'bombay'    THEN 'Mumbai'
            WHEN 'gurugram'  THEN 'Gurugram'
            WHEN 'gurgaon'   THEN 'Gurugram'
            WHEN 'hyderabad' THEN 'Hyderabad'
            WHEN 'hyd'       THEN 'Hyderabad'
        END AS city_clean,
        CASE
            WHEN source_system = 'legacy_pos'
                THEN datetime(replace(replace(created_at, 'T', ' '), 'Z', ''), '+5 hours', '+30 minutes')
            ELSE datetime(created_at)
        END AS created_at_ist,
        source_system,
        status,
        gmv,
        discount,
        delivery_fee,
        promo_code,
        promised_minutes,
        delivered_minutes,
        is_test,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY CASE WHEN source_system = 'app' THEN 0 ELSE 1 END
        ) AS rn
    FROM raw_orders
),
clean_base AS (
    SELECT *
    FROM standardized
    WHERE rn = 1
      AND is_test = 0
),
refunds AS (
    SELECT
        REPLACE(order_id, '-R', '') AS base_order_id,
        SUM(-gmv) AS refund_amount
    FROM clean_base
    WHERE status = 'REFUNDED'
    GROUP BY REPLACE(order_id, '-R', '')
)
SELECT
    o.order_id,
    o.customer_id,
    o.store_id,
    o.rider_id,
    o.city_clean AS city,
    o.created_at_ist,
    CAST(strftime('%H', o.created_at_ist) AS INTEGER) AS hour,
    CASE
        WHEN CAST(strftime('%H', o.created_at_ist) AS INTEGER) BETWEEN 0 AND 3 THEN 'Night'
        ELSE 'Day'
    END AS period,
    CASE WHEN o.delivered_minutes <= o.promised_minutes THEN 1 ELSE 0 END AS on_time,
    o.gmv,
    COALESCE(r.refund_amount, 0.0) AS refund_amount,
    o.gmv - COALESCE(r.refund_amount, 0.0) AS net_gmv,
    o.discount,
    o.delivery_fee
FROM clean_base o
LEFT JOIN refunds r ON o.order_id = r.base_order_id
WHERE o.status = 'DELIVERED';
