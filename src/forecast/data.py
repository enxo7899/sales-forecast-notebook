"""Load the sales CSV into a dense day x series panel."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import holiday_name

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "sales.csv"
PAD = 7  # calendar rows added after the last observed day so we can forecast beyond the data


@dataclass
class Panel:
    dates: pd.DatetimeIndex      # n_days + PAD calendar days
    series: list                 # [(shop, product), ...] one column of the arrays per entry
    units: np.ndarray            # (n_days + PAD, n_series); NaN after the last observed day
    promo: np.ndarray            # planned promotion flag; 0 where unknown (future)
    stockout: np.ndarray         # 1 where recorded sales understate demand
    temp: np.ndarray             # city temperature; NaN in the future
    holiday: np.ndarray          # 1 on public holidays (calendar, known in advance)
    n_days: int                  # observed days

    @property
    def n_series(self) -> int:
        return len(self.series)


def load_sales(path: Path | str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[], dtype={"holiday": str})


def make_panel(df: pd.DataFrame) -> Panel:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    series = sorted({(s, p) for s, p in zip(df["shop"], df["product"])})
    first, last = df["date"].min(), df["date"].max()
    obs = pd.date_range(first, last, freq="D")
    n = len(obs)
    dates = pd.date_range(first, periods=n + PAD, freq="D")
    wide = {}
    for col in ("units_sold", "promo", "stockout"):
        w = df.pivot_table(index="date", columns=["shop", "product"], values=col, aggfunc="sum")
        wide[col] = w.reindex(index=obs, columns=pd.MultiIndex.from_tuples(series)).to_numpy(dtype=float)
    pad = np.full((PAD, len(series)), np.nan)
    units = np.vstack([wide["units_sold"], pad])
    promo = np.vstack([wide["promo"], np.zeros((PAD, len(series)))])
    stock = np.vstack([wide["stockout"], np.zeros((PAD, len(series)))])
    temp_obs = df.groupby("date")["temp_c"].first().reindex(obs).to_numpy(dtype=float)
    temp = np.append(temp_obs, np.full(PAD, np.nan))
    hol = np.array([1.0 if holiday_name(d.date()) else 0.0 for d in dates])
    return Panel(dates, series, units, promo, stock, temp, hol, n)
