import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast.backtest import TEST_DAYS, backtest_origins
from forecast.baselines import moving_average, seasonal_naive
from forecast.calendar import holiday_name
from forecast.features import FEATURES, build_features
from forecast.metrics import bias, mae, wape
from forecast.recommend import LEVELS, interval, ratio_quantiles, recommend_order

ROOT = Path(__file__).resolve().parents[1]


# ---------- data and calendar
def test_data_file_is_labelled_synthetic_and_has_three_shops_and_twelve_products():
    df = pd.read_csv(ROOT / "data" / "sales.csv", keep_default_na=False)
    assert df["shop"].nunique() == 3 and df["product"].nunique() == 12
    assert (df["units_sold"] >= 0).all()
    assert df["stockout"].sum() >= 2, "the data should contain a couple of stock-outs"
    assert "SYNTHETIC" in (ROOT / "scripts" / "make_data.py").read_text()


def test_albanian_public_holidays_are_recognised():
    import datetime as dt
    assert holiday_name(dt.date(2026, 11, 28)) == "Independence Day"
    assert holiday_name(dt.date(2025, 3, 14)) == "Summer Day"
    assert holiday_name(dt.date(2026, 5, 27)) == "Eid al-Adha"
    assert holiday_name(dt.date(2026, 11, 3)) == ""


# ---------- leakage
def test_features_never_use_sales_after_the_forecast_origin(panel):
    origin = 900
    clean = build_features(panel, np.array([origin]))
    spoiled = type(panel)(**{**panel.__dict__})
    spoiled.units = panel.units.copy()
    spoiled.units[origin + 1:, :] = 99999.0           # destroy the future
    spoiled.temp = panel.temp.copy()
    spoiled.temp[origin + 1:] = 99.0
    after = build_features(spoiled, np.array([origin]))
    cols = [c for c in FEATURES + ["snaive", "ma14"]]
    pd.testing.assert_frame_equal(clean[cols], after[cols])


def test_every_lag_feature_points_at_or_before_the_origin(panel):
    f = build_features(panel, np.array([600]))
    # lag7 of the target (origin + h) is a day <= origin for every horizon up to 7
    assert ((f["target"] - 7) <= f["origin"]).all()
    assert (f["h"].between(1, 7)).all()
    with pytest.raises(ValueError):
        build_features(panel, np.array([600]), horizons=[8])


def test_origin_after_the_last_observed_day_is_refused(panel):
    with pytest.raises(ValueError):
        build_features(panel, np.array([panel.n_days]))


# ---------- backtest windows
def test_backtest_covers_exactly_the_last_six_months(study):
    p, bt = study.panel, study.bt
    assert bt.last_target - bt.first_target + 1 == TEST_DAYS
    assert bt.rows["target"].min() == bt.first_target
    assert bt.rows["target"].max() == bt.last_target


def test_each_backtest_forecast_looks_one_to_seven_days_ahead(study):
    r = study.bt.rows
    assert ((r["target"] - r["origin"]) == r["h"]).all()
    assert r["h"].between(1, 7).all()
    assert set(r["h"].unique()) == set(range(1, 8))


def test_models_are_trained_only_on_days_up_to_their_refit_date(study):
    for fit in study.bt.fits:
        assert fit["train_max_target"] <= fit["refit_origin"]
    assert len(study.bt.fits) >= 6


def test_backtest_origins_leave_room_for_a_full_week_inside_the_data():
    o = backtest_origins(1000)
    assert o.max() + 7 == 999 and o.min() + 1 == 1000 - TEST_DAYS


# ---------- baselines
def test_seasonal_naive_is_the_same_weekday_last_week():
    units = np.arange(100, dtype=float)
    assert seasonal_naive(units, origin=50, horizon=3) == units[46]
    assert seasonal_naive(units, origin=50, horizon=7) == units[50]
    with pytest.raises(ValueError):
        seasonal_naive(units, 50, 8)


def test_moving_average_uses_only_the_window_ending_at_the_origin():
    units = np.array([1.0] * 10 + [5.0, 5.0, 5.0, 1000.0])
    assert moving_average(units, origin=12, window=3) == 5.0   # 1000 comes after the origin
    assert moving_average(units, origin=9, window=10) == 1.0


def test_baseline_columns_in_the_backtest_match_the_direct_calculation(study, panel):
    r = study.bt.rows.sample(200, random_state=1)
    for _, row in r.iterrows():
        col = int(row["series"])
        assert row["snaive"] == seasonal_naive(panel.units[:, col], int(row["origin"]), int(row["h"]))
        assert row["ma14"] == pytest.approx(moving_average(panel.units[:, col], int(row["origin"]), 14))


# ---------- metrics
def test_mae_wape_and_bias_on_a_tiny_example():
    actual, forecast = [10, 20, 30], [12, 18, 36]
    assert mae(actual, forecast) == pytest.approx(10 / 3)
    assert wape(actual, forecast) == pytest.approx(10 / 60)
    assert bias(actual, forecast) == pytest.approx(6 / 60)


def test_bias_is_negative_when_the_forecast_is_too_low():
    assert bias([10, 10], [5, 5]) == pytest.approx(-0.5)


def test_stockout_days_are_not_scored_but_are_counted(study):
    m = study.results["meta"]
    assert m["n_stockout_rows_skipped"] > 0
    assert m["n_scored_rows"] == len(study.rows[study.rows["stockout"] == 0])


# ---------- order recommendation and intervals
def test_order_recommendation_is_never_negative():
    q = ratio_quantiles([100, 110, 90, 105], [100, 100, 100, 100])
    assert recommend_order(100, LEVELS, q, 0.9, stock_on_hand=10_000) == 0
    assert recommend_order(100, LEVELS, q, 0.9, stock_on_hand=-5) >= 0
    assert recommend_order(0, LEVELS, q, 0.9, stock_on_hand=0) == 0


def test_higher_service_level_never_orders_less_and_more_stock_orders_less():
    rng = np.random.default_rng(0)
    f = rng.uniform(50, 150, 300)
    q = ratio_quantiles(f * rng.uniform(0.7, 1.4, 300), f)
    orders = [recommend_order(500, LEVELS, q, s, 100) for s in (0.5, 0.7, 0.9, 0.99)]
    assert orders == sorted(orders)
    assert recommend_order(500, LEVELS, q, 0.9, 300) < recommend_order(500, LEVELS, q, 0.9, 100)


def test_order_is_forecast_at_the_service_level_minus_stock_on_hand():
    q = [1.0] * len(LEVELS)
    assert recommend_order(200, LEVELS, q, 0.9, 50) == 150
    with pytest.raises(ValueError):
        recommend_order(200, LEVELS, q, 1.0, 0)


def test_prediction_intervals_are_ordered_low_to_high(study):
    res = study.results
    for scope in res["chart"]["series"].values():
        for s in scope.values():
            assert all(lo <= m + 0.051 and m <= hi + 0.051 for lo, m, hi in zip(s["lo"], s["model"], s["hi"]))
            assert all(lo <= hi for lo, hi in zip(s["lo"], s["hi"]))
    for scope in res["planner"]["scopes"].values():
        for p in scope.values():
            assert p["ratio_q"] == sorted(p["ratio_q"])


def test_interval_function_orders_low_forecast_high():
    q = ratio_quantiles([80, 90, 100, 110, 130, 95, 105], [100] * 7)
    lo, hi = interval(100, LEVELS, q)
    assert lo < 100 < hi


# ---------- the study itself
def test_model_beats_both_baselines_overall_and_the_page_data_reports_where_it_does_not(study):
    m = study.results["metrics"]
    assert m["overall"]["model"]["wape"] < m["overall"]["snaive"]["wape"]
    assert m["overall"]["model"]["wape"] < m["overall"]["ma14"]["wape"]
    for row in m["by_product"]:            # each product carries an honest win/loss flag
        assert row["beats_snaive"] == (row["model"]["wape"] < row["snaive"]["wape"])
        assert row["beats_ma14"] == (row["model"]["wape"] < row["ma14"]["wape"])


# ---------- the demo page data
def test_results_json_was_made_from_the_committed_data_file():
    res = json.loads((ROOT / "docs" / "results.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256((ROOT / "data" / "sales.csv").read_bytes()).hexdigest()
    assert res["meta"]["data_sha256"] == sha, "run: python scripts/export_results.py"


def test_results_json_matches_a_fresh_run_of_the_study(study):
    committed = json.loads((ROOT / "docs" / "results.json").read_text(encoding="utf-8"))
    fresh = study.results
    for k in ("model", "snaive", "ma14"):
        assert fresh["metrics"]["overall"][k]["wape"] == pytest.approx(committed["metrics"]["overall"][k]["wape"], abs=0.005)
    assert [p["product"] for p in fresh["metrics"]["by_product"]] == [p["product"] for p in committed["metrics"]["by_product"]]
    a = fresh["planner"]["scopes"]["All"]["Kruasant"]["total"]
    b = committed["planner"]["scopes"]["All"]["Kruasant"]["total"]
    assert a == pytest.approx(b, rel=0.02)
    assert fresh["meta"] == {**committed["meta"]}, "run: python scripts/export_results.py"
