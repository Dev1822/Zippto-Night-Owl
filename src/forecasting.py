"""Time-aware 4-week night demand forecasting with rolling validation and residual bootstrap.

Key safeguards:
- Uses strictly historical observations at each validation origin (zero future data leakage).
- Uses identical rolling origins across all compared models.
- Generates weekly uncertainty directly from simulated weekly residual-bootstrap totals
  (never by summing daily lower/upper limits).
- Clearly labels the uncertainty band as an illustrative bootstrap range given only 8 weeks of data.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def _predict_model(history: np.ndarray, horizon: int, model_name: str) -> np.ndarray:
    """Forecast `horizon` daily night order counts using only `history` (no leakage)."""
    if model_name == "last_week_naive":
        return np.resize(history[-7:], horizon).astype(float)
    if model_name == "moving_avg_7d":
        return np.full(horizon, float(history[-7:].mean()))
    if model_name == "weekday_mean_28d":
        return np.resize(history[-28:].reshape(4, 7).mean(axis=0), horizon).astype(float)
    if model_name == "flat_mean_28d":
        return np.full(horizon, float(history[-28:].mean()))
    if model_name == "linear_trend":
        x = np.arange(len(history), dtype=float)
        slope, intercept = np.polyfit(x, history.astype(float), 1)
        x_fut = np.arange(len(history), len(history) + horizon, dtype=float)
        return np.maximum(0.0, intercept + slope * x_fut)
    raise ValueError(f"Unknown model: {model_name}")


def run_demand_forecast(
    delivered: pd.DataFrame,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compare lightweight models via rolling 4-origin 7-day validation and forecast W17-W20."""
    post_night = delivered[delivered["since_launch"] & delivered["is_night"]]
    daily = (
        post_night.groupby("order_date")
        .size()
        .sort_index()
        .rename("orders")
        .reset_index()
    )
    if len(daily) != 56:
        raise ValueError(f"Expected 56 post-launch days, found {len(daily)}.")

    y = daily["orders"].to_numpy(dtype=float)
    models = ["weekday_mean_28d", "flat_mean_28d", "linear_trend", "moving_avg_7d", "last_week_naive"]
    val_origins = [28, 35, 42, 49]  # Predict W13, W14, W15, W16 (28 validation days total)

    val_rows = []
    residuals_by_model: dict[str, np.ndarray] = {}
    for m in models:
        preds_all, actuals_all = [], []
        for origin in val_origins:
            p = _predict_model(y[:origin], 7, m)
            a = y[origin : origin + 7]
            preds_all.append(p)
            actuals_all.append(a)
        preds = np.concatenate(preds_all)
        actuals = np.concatenate(actuals_all)
        err = actuals - preds
        residuals_by_model[m] = err
        mae = float(np.abs(err).mean())
        rmse = float(np.sqrt((err ** 2).mean()))
        wape = float(100.0 * np.abs(err).sum() / actuals.sum())
        val_rows.append({
            "model": m,
            "mae_orders_per_day": mae,
            "rmse_orders_per_day": rmse,
            "wape_pct": wape,
        })

    validation_df = pd.DataFrame(val_rows).sort_values("mae_orders_per_day", ascending=True).reset_index(drop=True)
    best_model = str(validation_df.iloc[0]["model"])
    best_resids = residuals_by_model[best_model]

    # Forecast 28 days (Weeks 17-20: 23 Nov - 20 Dec 2026) — full precision internally
    last_date = daily["order_date"].iloc[-1]
    fut_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=28, freq="D")
    fut_preds = np.maximum(0.0, _predict_model(y, 28, best_model))
    week_ahead = np.arange(28) // 7 + 1

    # Reproducible residual bootstrap for illustrative daily AND weekly ranges
    rng = np.random.default_rng(seed)
    boot_paths = np.maximum(0.0, fut_preds[None, :] + rng.choice(best_resids, size=(n_boot, 28), replace=True))
    daily_lo = np.percentile(boot_paths, 2.5, axis=0)
    daily_hi = np.percentile(boot_paths, 97.5, axis=0)

    forecast_daily = pd.DataFrame({
        "order_date": fut_dates,
        "week_num": 16 + week_ahead,
        "week_label": [f"W{16 + int(w)}" for w in week_ahead],
        "orders": fut_preds,
        "ci_low": daily_lo,
        "ci_high": daily_hi,
        "model": best_model,
    })

    # Weekly uncertainty computed DIRECTLY from simulated weekly totals (never summing daily limits!)
    weekly_rows = []
    for w_idx in range(1, 5):
        col_slice = slice((w_idx - 1) * 7, w_idx * 7)
        wk_totals = boot_paths[:, col_slice].sum(axis=1)
        weekly_rows.append({
            "week_num": 16 + w_idx,
            "week_label": f"W{16 + w_idx}",
            "orders": float(fut_preds[col_slice].sum()),
            "ci_low": float(np.percentile(wk_totals, 2.5)),
            "ci_high": float(np.percentile(wk_totals, 97.5)),
            "series": "Forecast",
        })
    weekly_fc = pd.DataFrame(weekly_rows)

    daily_hist = daily.copy()
    daily_hist["week_num"] = np.arange(56) // 7 + 9
    weekly_actual = daily_hist.groupby("week_num", as_index=False)["orders"].sum()
    weekly_actual["week_label"] = [f"W{int(w)}" for w in weekly_actual["week_num"]]
    weekly_actual["series"] = "Actual"
    weekly_actual["ci_low"] = np.nan
    weekly_actual["ci_high"] = np.nan

    slope_day, _ = np.polyfit(np.arange(56, dtype=float), y, 1)

    return {
        "best_model": best_model,
        "validation": validation_df,
        "daily_history": daily_hist,
        "daily_forecast": forecast_daily,
        "weekly_actual": weekly_actual,
        "weekly_forecast": weekly_fc,
        "meta": {
            "total_28d_forecast": float(fut_preds.sum()),
            "avg_weekly_forecast": float(weekly_fc["orders"].mean()),
            "daily_linear_slope": float(slope_day),
            "weekly_linear_slope": float(slope_day * 7.0 * 7.0),
            "validation_origins": "Days 29-35 (W13), 36-42 (W14), 43-49 (W15), 50-56 (W16) — 28 validation days",
            "uncertainty_method": f"Illustrative residual bootstrap range (n={n_boot}, seed={seed}); NOT a calibrated 95% PI due to 8-week history.",
            "horizon": f"{fut_dates[0].date()} to {fut_dates[-1].date()}",
        },
    }
