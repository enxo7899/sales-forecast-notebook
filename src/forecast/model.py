"""Gradient-boosted model on the engineered features (scikit-learn, Poisson loss for counts)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import CATEGORICAL, FEATURES


def fit_model(train: pd.DataFrame) -> HistGradientBoostingRegressor:
    train = train[(train["stockout"] == 0) & train["y"].notna()]  # censored days teach the wrong demand
    cat_mask = [c in CATEGORICAL for c in FEATURES]
    model = HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.06, max_iter=350, max_leaf_nodes=24, min_samples_leaf=60,
        l2_regularization=1.0, categorical_features=cat_mask, early_stopping=False, random_state=0,
    )
    return model.fit(train[FEATURES], train["y"])


def predict(model, rows: pd.DataFrame) -> np.ndarray:
    return np.maximum(model.predict(rows[FEATURES]), 0.0)
