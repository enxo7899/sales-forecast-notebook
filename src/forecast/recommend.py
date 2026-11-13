"""Prediction intervals from past errors, and the order recommendation."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

LEVELS = [0.05, 0.1, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]


def ratio_quantiles(actual, forecast, levels=LEVELS) -> list:
    """Quantiles of actual/forecast from past forecasts. Always non-decreasing in the level."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    r = a[f > 0] / f[f > 0]
    q = np.quantile(r, levels)
    return np.maximum.accumulate(q).tolist()


def interpolate_level(levels, values, level: float) -> float:
    return float(np.interp(level, levels, values))


def recommend_order(forecast_total: float, levels, ratio_q, service_level: float, stock_on_hand: float) -> int:
    """Units to order: forecast at the chosen service level minus what is on the shelf.

    The target quantity is the forecast scaled by the past-error ratio at `service_level`
    (so a 90% service level means: in 9 of 10 comparable past weeks this much was enough).
    Never negative, always whole units.
    """
    if not 0 < service_level < 1:
        raise ValueError("service level must be between 0 and 1")
    need = forecast_total * interpolate_level(levels, ratio_q, service_level)
    return max(0, math.ceil(need - max(stock_on_hand, 0.0) - 1e-9))


def interval(forecast: float, levels, ratio_q, lo: float = 0.1, hi: float = 0.9) -> tuple:
    """(low, high) band: the forecast scaled by the past-error ratio at the lo and hi levels."""
    lo_r = interpolate_level(levels, ratio_q, lo)
    hi_r = interpolate_level(levels, ratio_q, hi)
    return forecast * lo_r, forecast * hi_r
