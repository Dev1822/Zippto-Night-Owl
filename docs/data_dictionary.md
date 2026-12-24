# Data Dictionary (`data/processed/facts.csv`)

Processed datasets are stored in CSV format for portability, readability and straightforward inspection. Explicit schema handling and Streamlit caching preserve data integrity and reduce repeated loading overhead.

| Column | Type | Description |
|---|---|---|
| `order_id` | string | Unique delivered transaction ID (after deduplication and test removal) |
| `customer_id` | string | Customer identifier (`C000000`–`C041999`) |
| `store_id` | string | Store identifier (28 stores; 16 `night_enabled`) |
| `city` | string | Canonical city (`Bengaluru`, `Mumbai`, `Gurugram`, `Hyderabad`) |
| `order_date` | datetime | Order calendar date in IST |
| `hour` | int | IST hour (`0`–`23`) |
| `hour_band` | string | 6 bands covering all 24 IST hours |
| `week_num` | int | Week index (`1`–`16`, W9 starts `2026-09-28`) |
| `since_launch` | bool | True if `created_at_ist >= 2026-09-28 00:00:00` |
| `is_night` | bool | True if `0 <= hour <= 3` IST |
| `period` | string | `Night` or `Day` |
| `experiment_group` | string | `control` or `free_delivery` |
| `gmv` | float | Gross merchandise value (INR) |
| `discount` | float | Promo discount (INR) |
| `delivery_fee` | float | Delivery fee collected (INR; Night Control = 25, Free = 0, Day = 15) |
| `refund_amount` | float | Positive refund amount joined from `-R` rows (INR; 0 if unrefunded) |
| `net_gmv` | float | `gmv - refund_amount` |
| `promised_minutes` / `delivered_minutes` | int/float | SLA target vs actual delivery time |
| `on_time` | bool | `delivered_minutes <= promised_minutes` |
| `net_revenue` | float | `0.22 * (gmv - discount) + delivery_fee` |
| `rider_cost` / `packaging_cost` | float | Hourly rider cost (₹58/42/34) and ₹7 packaging |
| `var_cm` | float | `net_revenue - rider_cost - packaging_cost` |
| `direct_store_cost` / `idle_store_cost` | float | Allocated active and zero-order night store shift costs |
| `full_cm` | float | `var_cm - direct_store_cost - idle_store_cost` |
| `full_cm_refund_adj` | float | Sensitivity deducting `0.22 * refund_amount` |
