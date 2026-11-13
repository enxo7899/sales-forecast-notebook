"""Rolling-origin backtest: forecast every day for the next 7 days, refit every 4 weeks.

Test window: the last 182 days of data. For each origin o, the model that is used was
trained only on rows whose target day is <= the refit date (<= o), so it never saw
anything it is asked to predict.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Panel
from .features import MAX_H, MIN_ORIGIN, build_features
from .model import fit_model, predict

TEST_DAYS = 182
REFIT_EVERY = 28


@dataclass
class BacktestResult:
    rows: pd.DataFrame                     # one row per (origin, h, series) with model / snaive / ma14
    fits: list = field(default_factory=list)  # [{"refit_origin", "train_max_target", "n_train"}]
    first_target: int = 0
    last_target: int = 0


def backtest_origins(n_days: int, test_days: int = TEST_DAYS) -> np.ndarray:
    """Origins whose whole 7-day window lies inside the last `test_days` days."""
    first_target = n_days - test_days
    return np.arange(first_target - 1, n_days - MAX_H)


def run_backtest(panel: Panel, test_days: int = TEST_DAYS, refit_every: int = REFIT_EVERY) -> BacktestResult:
    n = panel.n_days
    all_origins = np.arange(MIN_ORIGIN, n - 1)
    feats = build_features(panel, all_origins)
    feats = feats[feats["target"] < n]
    origins = backtest_origins(n, test_days)
    chunks, fits = [], []
    for start in range(0, len(origins), refit_every):
        block = origins[start:start + refit_every]
        refit_origin = int(block[0])
        train = feats[feats["target"] <= refit_origin]
        model = fit_model(train)
        fits.append({"refit_origin": refit_origin, "train_max_target": int(train["target"].max()), "n_train": int(len(train))})
        test = feats[feats["origin"].isin(block)].copy()
        test["model"] = predict(model, test)
        chunks.append(test)
    rows = pd.concat(chunks, ignore_index=True)
    return BacktestResult(rows, fits, n - test_days, n - 1)
