"""Run the whole study once and return every number the notebook, README and demo page use."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import BacktestResult, TEST_DAYS, REFIT_EVERY, run_backtest
from .data import DATA_PATH, Panel, load_sales, make_panel
from .features import MAX_H, build_features
from .metrics import mae, summarize, wape
from .model import fit_model, predict
from .recommend import LEVELS, interval, ratio_quantiles, recommend_order

MODELS = ("model", "snaive", "ma14")
ALL = "All"
SIM_LEVELS = (0.5, 0.8, 0.95)
BAND = (0.1, 0.9)


@dataclass
class Run:
    panel: Panel
    bt: BacktestResult
    rows: pd.DataFrame      # backtest rows with shop / product / date columns
    results: dict


def file_sha256(path=DATA_PATH) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _decorate(panel: Panel, rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows["shop"] = [panel.series[i][0] for i in rows["series"]]
    rows["product"] = [panel.series[i][1] for i in rows["series"]]
    rows["origin_date"] = panel.dates[rows["origin"]]
    rows["target_date"] = panel.dates[rows["target"]]
    return rows


def weekly_sums(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (origin, shop, product): sums over the 7-day horizon. Weeks with a stock-out are flagged."""
    g = rows.groupby(["origin", "shop", "product"], as_index=False).agg(
        n=("h", "size"), y=("y", "sum"), model=("model", "sum"), snaive=("snaive", "sum"),
        ma14=("ma14", "sum"), stockout=("stockout", "max"), origin_date=("origin_date", "first"))
    return g[g["n"] == MAX_H]


def scope_frame(rows: pd.DataFrame, shop: str, product: str) -> pd.DataFrame:
    """Sum the daily rows of a scope (one shop or all, one product or all) per (origin, target)."""
    r = rows
    if shop != ALL:
        r = r[r["shop"] == shop]
    if product != ALL:
        r = r[r["product"] == product]
    return r.groupby(["origin", "target", "h"], as_index=False).agg(
        y=("y", "sum"), model=("model", "sum"), snaive=("snaive", "sum"), ma14=("ma14", "sum"),
        stockout=("stockout", "max"), target_date=("target_date", "first"))


def _r(x, k=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


def _met(m: dict) -> dict:
    return {k: {"mae": _r(v["mae"], 2), "wape": _r(v["wape"], 5), "bias": _r(v["bias"], 5)} for k, v in m.items()}


def _prior_ratio_quantiles(wk: pd.DataFrame, origin: int, levels) -> list:
    prior = wk[(wk["origin"] + MAX_H <= origin) & (wk["stockout"] == 0)]
    return ratio_quantiles(prior["y"], prior["model"], levels)


def order_simulation(wk: pd.DataFrame, origin_dates, sundays: list) -> dict:
    """Weekly order for every shop-product, Sunday by Sunday, using only what was known at that Sunday."""
    out = {k: {"ordered": 0.0, "unsold": 0.0, "short": 0.0, "demand": 0.0} for k in
           ["last_week", "ma14"] + [f"model_{int(l * 100)}" for l in SIM_LEVELS]}
    for o in sundays:
        cur = wk[(wk["origin"] == o) & (wk["stockout"] == 0)]
        for prod, grp in cur.groupby("product"):
            pool = wk[wk["product"] == prod]
            prior = pool[(pool["origin"] + MAX_H <= o) & (pool["stockout"] == 0)]
            q = ratio_quantiles(prior["y"], prior["model"], LEVELS)
            for _, w in grp.iterrows():
                orders = {"last_week": w["snaive"], "ma14": w["ma14"]}
                for lvl in SIM_LEVELS:
                    orders[f"model_{int(lvl * 100)}"] = w["model"] * float(np.interp(lvl, LEVELS, q))
                for k, qty in orders.items():
                    qty = float(np.ceil(qty))
                    d = float(w["y"])
                    out[k]["ordered"] += qty
                    out[k]["demand"] += d
                    out[k]["unsold"] += max(qty - d, 0)
                    out[k]["short"] += max(d - qty, 0)
    res = {}
    for k, v in out.items():
        res[k] = {"ordered": int(v["ordered"]), "unsold": int(v["unsold"]), "short": int(v["short"]),
                  "fill_rate": _r(1 - v["short"] / v["demand"], 4), "unsold_share": _r(v["unsold"] / v["ordered"], 4)}
    return res


def run(test_days: int = TEST_DAYS) -> Run:
    df = load_sales()
    panel = make_panel(df)
    n = panel.n_days
    bt = run_backtest(panel, test_days)
    rows = _decorate(panel, bt.rows)
    ev = rows[rows["stockout"] == 0]           # days with a stock-out are not scored: true demand is unknown
    origins = np.sort(rows["origin"].unique())
    mid = origins[len(origins) // 2]
    is_sunday = panel.dates[origins].dayofweek == 6
    sundays = [int(o) for o in origins[is_sunday]]

    products = sorted({p for _, p in panel.series})
    shops = sorted({s for s, _ in panel.series})

    # ---- metrics
    overall = summarize(ev)
    by_product = []
    wk = weekly_sums(rows)
    wk_ok = wk[wk["stockout"] == 0]
    for p in products:
        e = ev[ev["product"] == p]
        w = wk_ok[wk_ok["product"] == p]
        m = summarize(e)
        by_product.append({
            "product": p, "avg_daily_units": _r(e["y"].mean(), 1), **_met(m),
            "week_wape": {k: _r(wape(w["y"], w[k]), 4) for k in MODELS},
            "beats_snaive": bool(m["model"]["wape"] < m["snaive"]["wape"]),
            "beats_ma14": bool(m["model"]["wape"] < m["ma14"]["wape"]),
        })
    by_shop = [{"shop": s, **_met(summarize(ev[ev["shop"] == s]))} for s in shops]
    by_horizon = [{"h": h, **{k: _r(wape(ev[ev["h"] == h]["y"], ev[ev["h"] == h][k]), 4) for k in MODELS}}
                  for h in range(1, MAX_H + 1)]
    sunday_rows = ev[ev["origin"].isin(sundays)]
    hol_t, hol_next = panel.holiday[ev["target"].to_numpy()] > 0, panel.holiday[ev["target"].to_numpy() + 1] > 0
    promo_t = ev["promo_target"].to_numpy() > 0
    day_types = {"public holiday": hol_t, "day before a holiday": hol_next & ~hol_t, "promotion day": promo_t & ~hol_t,
                 "ordinary day": ~hol_t & ~hol_next & ~promo_t}
    by_daytype = [{"type": k, "rows": int(m.sum()), **_met(summarize(ev[m]))} for k, m in day_types.items()]
    overall_week = {k: _r(wape(wk_ok["y"], wk_ok[k]), 4) for k in MODELS}

    # ---- interval coverage: calibrate on the first half of origins, test on the second half
    cal_rows, test_rows = ev[ev["origin"] < mid], ev[ev["origin"] >= mid]
    cover_daily = []
    for p in products:
        q = ratio_quantiles(cal_rows[cal_rows["product"] == p]["y"], cal_rows[cal_rows["product"] == p]["model"], LEVELS)
        t = test_rows[test_rows["product"] == p]
        lo, hi = t["model"] * np.interp(BAND[0], LEVELS, q), t["model"] * np.interp(BAND[1], LEVELS, q)
        cover_daily.append(float(((t["y"] >= lo) & (t["y"] <= hi)).mean()))
    cover_week = []
    for p in products:
        c, t = wk_ok[(wk_ok["origin"] < mid) & (wk_ok["product"] == p)], wk_ok[(wk_ok["origin"] >= mid) & (wk_ok["product"] == p)]
        q = ratio_quantiles(c["y"], c["model"], LEVELS)
        lo, hi = t["model"] * np.interp(BAND[0], LEVELS, q), t["model"] * np.interp(BAND[1], LEVELS, q)
        cover_week.append(float(((t["y"] >= lo) & (t["y"] <= hi)).mean()))
    # service-level check for the order rule: how often was the chosen quantity enough?
    service_check = []
    for lvl in (0.8, 0.9, 0.95):
        hits = []
        for p in products:
            c, t = wk_ok[(wk_ok["origin"] < mid) & (wk_ok["product"] == p)], wk_ok[(wk_ok["origin"] >= mid) & (wk_ok["product"] == p)]
            q = ratio_quantiles(c["y"], c["model"], LEVELS)
            hits.append((t["y"] <= t["model"] * np.interp(lvl, LEVELS, q)).to_numpy())
        service_check.append({"target": lvl, "achieved": _r(float(np.concatenate(hits).mean()), 4)})

    # ---- chart series: the forecast made each Sunday evening for the week ahead
    scopes = [ALL] + shops
    chart_products = [ALL] + products
    series = {}
    dates_out = None
    for sc in scopes:
        series[sc] = {}
        for p in chart_products:
            f = scope_frame(rows, sc, p)
            q = ratio_quantiles(f[(f["origin"] < mid) & (f["stockout"] == 0)]["y"], f[(f["origin"] < mid) & (f["stockout"] == 0)]["model"], LEVELS)
            f = f[f["origin"].isin(sundays)].sort_values("target")
            lo_hi = [interval(m, LEVELS, q, *BAND) for m in f["model"]]
            if dates_out is None:
                dates_out = [d.strftime("%Y-%m-%d") for d in f["target_date"]]
            series[sc][p] = {
                "actual": [_r(v) for v in f["y"]], "model": [_r(v) for v in f["model"]],
                "snaive": [_r(v) for v in f["snaive"]], "ma14": [_r(v) for v in f["ma14"]],
                "lo": [_r(a) for a, _ in lo_hi], "hi": [_r(b) for _, b in lo_hi],
                "stockout": [int(v) for v in f["stockout"]],
            }

    # ---- order simulation (second half of the Sundays, calibrated only on earlier weeks)
    sim_sundays = sundays[len(sundays) // 2:]
    sim = order_simulation(wk, None, sim_sundays)

    # ---- final model and next week's planner
    all_origins = np.arange(28, n - 1)
    feats = build_features(panel, all_origins)
    train = feats[feats["target"] < n]
    final = fit_model(train)
    nxt = build_features(panel, np.array([n - 1]))
    nxt["pred"] = predict(final, nxt)
    next_dates = [panel.dates[n + h].strftime("%Y-%m-%d") for h in range(0, MAX_H)]
    nxt["shop"] = [panel.series[i][0] for i in nxt["series"]]
    nxt["product"] = [panel.series[i][1] for i in nxt["series"]]
    planner = {}
    for sc in scopes:
        planner[sc] = {}
        for p in products:
            sel = nxt[(nxt["product"] == p) & ((nxt["shop"] == sc) | (sc == ALL))]
            daily = sel.groupby("h")["pred"].sum().to_numpy()
            ww = wk_ok[(wk_ok["product"] == p)]
            if sc != ALL:
                ww = ww[ww["shop"] == sc]
            else:
                ww = ww.groupby("origin", as_index=False).agg(y=("y", "sum"), model=("model", "sum"))
                full = wk[(wk["product"] == p)].groupby("origin")["stockout"].max()
                ww = ww[ww["origin"].isin(full[full == 0].index)]
            q = ratio_quantiles(ww["y"], ww["model"], LEVELS)
            total = float(daily.sum())
            planner[sc][p] = {
                "daily": [_r(v) for v in daily], "total": _r(total, 1), "ratio_q": [_r(v, 4) for v in q],
                "stock_example": int(round(total * 0.25)),
            }

    results = {
        "meta": {
            "synthetic": True, "business": "Petrit's Bakery (fictional)",
            "data_sha256": file_sha256(), "n_rows": int(len(df)),
            "data_start": str(panel.dates[0].date()), "data_end": str(panel.dates[n - 1].date()),
            "n_shops": len(shops), "n_products": len(products), "n_series": panel.n_series,
            "test_days": test_days, "test_start": str(panel.dates[bt.first_target].date()), "test_end": str(panel.dates[bt.last_target].date()),
            "horizon_days": MAX_H, "refit_every_days": REFIT_EVERY, "n_refits": len(bt.fits),
            "n_origins": int(len(origins)), "n_scored_rows": int(len(ev)),
            "n_stockout_rows_skipped": int((rows["stockout"] > 0).sum()),
            "model": "HistGradientBoostingRegressor (scikit-learn), Poisson loss",
            "next_week_start": next_dates[0], "next_week_end": next_dates[-1],
        },
        "levels": LEVELS,
        "shops": shops, "products": products,
        "metrics": {
            "overall": _met(overall), "overall_week_wape": overall_week,
            "overall_sunday_origins": _met(summarize(sunday_rows)),
            "by_product": by_product, "by_shop": by_shop, "by_horizon": by_horizon, "by_daytype": by_daytype,
        },
        "intervals": {
            "band": list(BAND), "daily_coverage": _r(float(np.mean(cover_daily)), 4),
            "weekly_coverage": _r(float(np.mean(cover_week)), 4), "service_check": service_check,
            "calibrated_on": "first half of backtest origins; coverage measured on the second half",
        },
        "order_simulation": {"weeks": len(sim_sundays), "policies": sim},
        "chart": {"dates": dates_out, "series": series},
        "planner": {"dates": next_dates, "scopes": planner},
    }
    return Run(panel, bt, rows, results)
