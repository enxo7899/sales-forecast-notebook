"""Forecast error metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.mean(np.abs(f - a)))


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: total absolute error / total actual. 0.20 = 20%."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.sum(np.abs(f - a)) / np.sum(a))


def bias(actual, forecast) -> float:
    """Signed: +0.05 means forecasts total 5% above what sold (over-ordering)."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float((np.sum(f) - np.sum(a)) / np.sum(a))


def summarize(df: pd.DataFrame, models=("model", "snaive", "ma14")) -> dict:
    out = {}
    for m in models:
        out[m] = {"mae": mae(df["y"], df[m]), "wape": wape(df["y"], df[m]), "bias": bias(df["y"], df[m])}
    return out
