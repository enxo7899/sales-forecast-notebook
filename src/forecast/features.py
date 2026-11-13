"""Feature engineering for the direct multi-horizon forecast.

One row = (forecast origin o, horizon h, series s) and predicts units sold on day o+h.
Everything taken from sales or weather is read at or before the origin day `o`.
Only calendar facts (weekday, public holidays) and the planned promotion flag of
the target day are read from the future, because a shop knows those in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Panel

MAX_H = 7
MIN_ORIGIN = 28  # need 28 days of history for the longest lag
FEATURES = [
    "h", "dow", "month", "doy_sin", "doy_cos", "is_holiday", "days_to_holiday", "days_since_holiday",
    "promo_target", "promo_lag7", "lag7", "lag14", "lag21", "lag28", "mean7", "mean28",
    "ratio7_28", "temp7", "temp_trend", "shop", "product",
]
CATEGORICAL = ["shop", "product"]


def _days_to_next(flags: np.ndarray, cap: int = 7) -> np.ndarray:
    n = len(flags)
    out = np.full(n, cap, dtype=float)
    nxt = None
    for i in range(n - 1, -1, -1):
        if flags[i]:
            nxt = i
        if nxt is not None:
            out[i] = min(cap, nxt - i)
    return out


def _days_since_last(flags: np.ndarray, cap: int = 7) -> np.ndarray:
    n = len(flags)
    out = np.full(n, cap, dtype=float)
    last = None
    for i in range(n):
        if flags[i]:
            last = i
        if last is not None:
            out[i] = min(cap, i - last)
    return out


def build_features(panel: Panel, origins: np.ndarray, horizons=range(1, MAX_H + 1)) -> pd.DataFrame:
    """Return one row per (origin, horizon, series) with features, target and baselines."""
    origins = np.asarray(origins, dtype=int)
    horizons = np.asarray(list(horizons), dtype=int)
    if horizons.max() > MAX_H:
        raise ValueError(f"horizon above {MAX_H} would need lags from after the origin")
    if origins.min() < MIN_ORIGIN:
        raise ValueError(f"origins must be >= {MIN_ORIGIN} so 28 days of history exist")
    if origins.max() > panel.n_days - 1:
        raise ValueError("an origin cannot be after the last observed day")

    S = panel.n_series
    oo, hh, ss = np.meshgrid(origins, horizons, np.arange(S), indexing="ij")
    o, h, s = oo.ravel(), hh.ravel(), ss.ravel()
    t = o + h
    U = np.nan_to_num(panel.units, nan=0.0)  # NaN only after the last day; never read at <= origin
    cs = np.vstack([np.zeros((1, S)), np.cumsum(U, axis=0)])

    def window_mean(k):  # mean of the k days ending at the origin
        return (cs[o + 1, s] - cs[o + 1 - k, s]) / k

    tempc = np.concatenate([[0.0], np.cumsum(np.nan_to_num(panel.temp, nan=0.0))])
    temp7 = (tempc[o + 1] - tempc[o - 6]) / 7
    temp28 = (tempc[o + 1] - tempc[o - 27]) / 28

    dates = panel.dates
    d_t = dates[t]
    to_hol = _days_to_next(panel.holiday > 0)
    since_hol = _days_since_last(panel.holiday > 0)
    mean7, mean28 = window_mean(7), window_mean(28)
    angle = 2 * np.pi * d_t.dayofyear.to_numpy() / 365.25
    shop_names = sorted({sp[0] for sp in panel.series})
    prod_names = sorted({sp[1] for sp in panel.series})
    shop_code = np.array([shop_names.index(sp[0]) for sp in panel.series])[s]
    prod_code = np.array([prod_names.index(sp[1]) for sp in panel.series])[s]

    n_real = panel.n_days
    y = np.where(t < n_real, panel.units[np.minimum(t, n_real - 1), s], np.nan)
    so = np.where(t < n_real, panel.stockout[np.minimum(t, n_real - 1), s], 0.0)

    f = pd.DataFrame({
        "origin": o, "target": t, "h": h, "series": s,
        "dow": d_t.dayofweek.to_numpy(), "month": d_t.month.to_numpy(),
        "doy_sin": np.sin(angle), "doy_cos": np.cos(angle),
        "is_holiday": panel.holiday[t], "days_to_holiday": to_hol[t], "days_since_holiday": since_hol[t],
        "promo_target": panel.promo[t, s], "promo_lag7": panel.promo[t - 7, s],
        "lag7": U[t - 7, s], "lag14": U[t - 14, s], "lag21": U[t - 21, s], "lag28": U[t - 28, s],
        "mean7": mean7, "mean28": mean28, "ratio7_28": mean7 / np.maximum(mean28, 0.5),
        "temp7": temp7, "temp_trend": temp7 - temp28,
        "shop": shop_code, "product": prod_code,
        "y": y, "stockout": so,
        # baselines, read from the same past
        "snaive": U[t - 7, s],      # same weekday last week
        "ma14": window_mean(14),    # flat 14-day moving average
    })
    return f
