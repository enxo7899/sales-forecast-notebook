"""Generate data/sales.csv: SYNTHETIC daily sales for a fictional bakery-cafe chain.

Petrit's Bakery does not exist. Every row is produced by this script with a fixed
seed, so `python scripts/make_data.py` always writes the same file.

Built-in structure (what a forecast should find):
  weekly rhythm, Albanian public holidays, summer tourism, planned promotions,
  temperature and rain, a yearly growth trend, shop-level weekly noise, random
  noise, and a few stock-outs where recorded sales understate real demand.
"""
from __future__ import annotations

import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forecast.calendar import holiday_name  # noqa: E402

SEED = 7
START = dt.date(2023, 11, 1)
END = dt.date(2026, 11, 1)  # a Sunday: the forecast is made on Sunday evening for Mon-Sun

SHOPS = {  # multiplier, tourism sensitivity, weekend factor for office-type products
    "Blloku": (1.25, 0.20, 0.70),
    "Komuna e Parisit": (0.95, 0.05, 1.20),
    "Sheshi Skenderbej": (1.00, 0.45, 1.00),
}

# name: (base units/day at a shop with multiplier 1, weekday profile Mon..Sun,
#        tourism, temperature coefficient per degC, holiday multiplier, eve-of-holiday multiplier,
#        price in ALL, office-type?)
OFFICE = [1.08, 1.10, 1.10, 1.06, 1.02, 0.78, 0.62]
FLAT = [0.95, 0.95, 0.97, 0.98, 1.05, 1.12, 1.10]
WEEKEND = [0.80, 0.82, 0.85, 0.92, 1.10, 1.35, 1.40]
PRODUCTS = {
    "Kruasant":          (55, FLAT,    0.30,  0.000, 0.85, 1.00, 120, False),
    "Byrek me spinaq":   (40, OFFICE,  0.10, -0.006, 0.80, 1.00, 130, True),
    "Byrek me mish":     (34, OFFICE,  0.10, -0.006, 0.80, 1.00, 160, True),
    "Pogaçe":            (28, OFFICE,  0.05, -0.004, 0.75, 1.00, 70,  True),
    "Bukë e bardhë":     (70, FLAT,    0.00,  0.000, 1.05, 1.25, 50,  False),
    "Bukë integrale":    (22, FLAT,    0.00,  0.000, 0.95, 1.10, 90,  False),
    "Bakllava":          (18, WEEKEND, 0.35,  0.000, 1.90, 1.45, 140, False),
    "Tulumba":           (12, WEEKEND, 0.25,  0.004, 1.60, 1.30, 110, False),
    "Petulla":           (16, WEEKEND, 0.10, -0.012, 1.10, 1.00, 100, False),
    "Sanduiç":           (30, OFFICE,  0.15,  0.003, 0.55, 0.95, 280, True),
    "Cheesecake":        (6,  WEEKEND, 0.15,  0.002, 1.35, 1.25, 320, False),
    "Limonadë":          (25, FLAT,    0.60,  0.050, 0.95, 1.00, 200, False),
}

# (shop, product, first day, last day, share of real demand that was actually sold)
STOCKOUTS = [
    ("Blloku", "Kruasant", "2024-08-14", "2024-08-15", 0.55),
    ("Komuna e Parisit", "Byrek me mish", "2025-03-08", "2025-03-08", 0.50),
    ("Sheshi Skenderbej", "Limonadë", "2025-07-26", "2025-07-27", 0.60),
    ("Blloku", "Bakllava", "2025-12-24", "2025-12-24", 0.45),
    ("Sheshi Skenderbej", "Limonadë", "2026-07-18", "2026-07-19", 0.60),
    ("Komuna e Parisit", "Pogaçe", "2026-06-06", "2026-06-06", 0.55),
]


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    days = pd.date_range(START, END, freq="D")
    n = len(days)
    doy = days.dayofyear.to_numpy()
    # city-wide weather: seasonal curve + persistent noise (Tirana: ~8C in January, ~27C in July)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.8 * ar[i - 1] + rng.normal(0, 1.6)
    temp = 17.0 - 9.5 * np.cos(2 * np.pi * (doy - 20) / 365.25) + ar
    rain_p = 0.10 + 0.22 * (1 + np.cos(2 * np.pi * (doy - 355) / 365.25)) / 2
    rain = np.where(rng.random(n) < rain_p, rng.exponential(6.0, n), 0.0)
    tourism_curve = np.exp(-0.5 * ((doy - 215) / 38.0) ** 2)  # peaks early August
    years = (np.arange(n)) / 365.25
    hol = np.array([holiday_name(d.date()) for d in days])
    is_hol = hol != ""
    eve = np.append(is_hol[1:], False)  # day before a holiday
    wd = days.dayofweek.to_numpy()

    rows = []
    for shop, (smult, stour, wk_office) in SHOPS.items():
        weeks = (np.arange(n) // 7)
        shop_week = np.exp(rng.normal(0, 0.05, weeks.max() + 1))[weeks]
        for pname, (base, prof, ptour, tcoef, hmult, emult, price, office) in PRODUCTS.items():
            prof = np.array(prof)
            dow = prof[wd]
            if office:
                dow = np.where(wd >= 5, dow * wk_office, dow)
            tour = 1 + (stour + ptour) * 1.6 * tourism_curve
            trend = 1 + 0.07 * years
            tfac = np.exp(tcoef * (temp - 18.0))
            rfac = 1 - np.minimum(rain, 12) * 0.012
            promo = np.zeros(n, dtype=int)
            for i in range(n):  # promos run 2-3 days, about 6% of days
                if promo[i] == 0 and rng.random() < 0.025:
                    promo[i:i + int(rng.integers(2, 4))] = 1
            pfac = 1 + 0.38 * promo
            hfac = np.where(is_hol, hmult, np.where(eve, emult, 1.0))
            lam = base * smult * dow * tour * trend * tfac * rfac * pfac * hfac * shop_week
            lam = np.clip(lam, 0.3, None)
            demand = rng.poisson(lam * rng.gamma(25.0, 1 / 25.0, n))
            sold = demand.copy()
            so = np.zeros(n, dtype=int)
            for s_shop, s_prod, a, b, share in STOCKOUTS:
                if s_shop == shop and s_prod == pname:
                    m = (days >= a) & (days <= b)
                    sold[m] = np.round(demand[m] * share).astype(int)
                    so[m] = 1
            price_eff = np.where(promo == 1, round(price * 0.8), price)
            rows.append(pd.DataFrame({
                "date": days.strftime("%Y-%m-%d"), "shop": shop, "product": pname,
                "units_sold": sold, "price_all": price_eff, "promo": promo,
                "temp_c": np.round(temp, 1), "rain_mm": np.round(rain, 1),
                "holiday": hol, "stockout": so,
            }))
    out = pd.concat(rows, ignore_index=True).sort_values(["date", "shop", "product"]).reset_index(drop=True)
    return out


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "data" / "sales.csv"
    out.parent.mkdir(exist_ok=True)
    df = build()
    df.to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {out} ({len(df):,} rows, {df['date'].min()} to {df['date'].max()}; SYNTHETIC)")


if __name__ == "__main__":
    main()
