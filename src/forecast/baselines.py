"""Naive baselines a shop could run in a spreadsheet."""
from __future__ import annotations

import numpy as np


def seasonal_naive(units: np.ndarray, origin: int, horizon: int) -> float:
    """Same weekday last week: the value 7 days before the target day."""
    target = origin + horizon
    if horizon > 7:
        raise ValueError("seasonal naive with a 7-day lag only covers horizons up to 7")
    return float(units[target - 7])


def moving_average(units: np.ndarray, origin: int, window: int = 14) -> float:
    """Flat forecast: mean of the `window` days up to and including the origin."""
    return float(np.mean(units[origin - window + 1: origin + 1]))
