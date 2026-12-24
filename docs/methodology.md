# Methodology

## 1. Definitions
- **Week 1 start:** `2026-08-03 00:00:00 IST`
- **Launch (Week 9 start):** `2026-09-28 00:00:00 IST`
- **Night:** `00:00:00` inclusive to `03:59:59` IST (`hour IN (0,1,2,3)`). `04:00:00` IST is Day.
- **Net GMV:** `GMV - linked refund_amount` (positive magnitude subtracted from parent delivered order).

## 2. Official Unit Economics Formula (`cost_sheet.json` & `cost_rider_by_hour.csv`)
- `Net Revenue = 0.22 × (GMV − Discount) + Delivery Fee`
- `Variable CM = Net Revenue − Rider Cost − Packaging Cost (₹7.00)`
- `Full CM = Variable CM − Direct Store Cost − Idle Store Cost`
- Night store fixed cost = `₹2,300` per night-enabled store per post-launch night (`16 × 56 = 896` store-nights = `₹20,60,800`).
- **Refund-adjusted sensitivity:** Deducts `0.22 × refund_amount` from `Net Revenue` (Night CM drops from `−₹21.52` to `−₹24.36`).

## 3. Statistical Inference (`src/experiment.py`)
- Primary experimental unit: **randomized customer** (`n = 42,000`, including zero-order non-buyers — ITT).
- **Conversion:** Two-proportion z-test with unpooled SE for the 95% CI.
- **Means (orders/user, GMV/user, CM/user, daytime change):** Welch's two-sample t-test.
- **Per-order ratios (AOV, fee, CM/order):** Customer-level **delta-method ratio linearization** (`influence_i = (y_i - μ·b_i) / mean(b)`), avoiding pseudo-replication from repeat orders.
- **Novelty decay:** Paired customer-level difference `Late (W13–16 mean) − Early (W9–12 mean)` compared across arms.
- **Zero-SE / degenerate tests:** Return `p_value = None` (`N/A`), never `z = 0 → p = 1.0`. Delivery fee is reported strictly as a compliance diagnostic (`100.0%` compliant).
- **Negative baseline suppression:** Relative % lift is suppressed via `safe_relative_lift()` whenever the control baseline is `≤ 0` or near zero.
- **Pre-launch activity adjustment:** Pooled-weight stratified standardization across `pre_active ∈ {0, 1}` adjusts conversion, orders/user, Variable CM/user, and Full CM/user for the `+1.05 pp` (`p = 0.0017`) baseline active-rate imbalance.

## 4. Forecasting (`src/forecasting.py`)
- 5 lightweight models compared on **identical rolling 4-origin validation windows** (Days 29–35, 36–42, 43–49, 50–56 — 28 validation days; no future leakage).
- Selected by lowest **MAE** (`moving_avg_7d`, MAE `16.78`, RMSE `21.64`, WAPE `3.29%`), reporting **MAE, RMSE, and WAPE**.
- Uncertainty uses a reproducible **residual bootstrap** (`n=1,000`, `seed=42`) simulating weekly totals directly, explicitly labeled as an **illustrative range** (not a calibrated 95% PI due to 8-week history).
