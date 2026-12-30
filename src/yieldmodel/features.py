"""Weather features per department and harvest year, and history features that only use earlier years."""

import numpy as np
import pandas as pd

WEATHER = [
    "tmax_mar_may",
    "tmax_jun_jul",
    "heat_days_jun_jul",
    "rain_oct_feb",
    "rain_mar_apr",
    "rain_may_jun",
    "sun_may_jun",
]


def season_features(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per harvest year from daily `tmax` (C), `rain` (mm) and `sun` (MJ/m2), indexed by date.

    Harvest year Y covers 1 October Y-1 to 31 July Y. Years with missing days are dropped.
    """
    d = daily.dropna(subset=["tmax", "rain", "sun"])
    month = d.index.month
    year = d.index.year + (month >= 10)
    rows = []
    for y, g in d.groupby(year):
        start, end = pd.Timestamp(y - 1, 10, 1), pd.Timestamp(y, 7, 31)
        g = g.loc[start:end]
        if len(g) < (end - start).days + 1:
            continue
        m = g.index.month
        rows.append(
            {
                "year": int(y),
                "tmax_mar_may": g.tmax[m.isin([3, 4, 5])].mean(),
                "tmax_jun_jul": g.tmax[m.isin([6, 7])].mean(),
                "heat_days_jun_jul": int((g.tmax[m.isin([6, 7])] > 30).sum()),
                "rain_oct_feb": g.rain[m.isin([10, 11, 12, 1, 2])].sum(),
                "rain_mar_apr": g.rain[m.isin([3, 4])].sum(),
                "rain_may_jun": g.rain[m.isin([5, 6])].sum(),
                "sun_may_jun": g.sun[m.isin([5, 6])].mean(),
            }
        )
    return pd.DataFrame(rows)


def add_history(table: pd.DataFrame, window: int = 5, min_years: int = 3) -> pd.DataFrame:
    """Add features that depend on a department's past. Every one of them uses strictly earlier years.

    base        mean yield of the previous `window` years (at least `min_years`)
    last_anom   last year's yield minus last year's `base`
    <w>_anom    weather minus that department's mean of the same feature over all earlier years
    """
    out = table.sort_values(["dep", "year"]).reset_index(drop=True)
    by = out.groupby("dep")
    out["last"] = by["yield"].shift(1)
    out["base"] = by["yield"].transform(lambda s: s.shift(1).rolling(window, min_periods=min_years).mean())
    out["expanding"] = by["yield"].transform(lambda s: s.shift(1).expanding(min_periods=min_years).mean())
    out["trend"] = np.nan
    for _, g in out.groupby("dep"):
        for i in range(min_years, len(g)):
            past = g.iloc[:i]
            slope, icpt = np.polyfit(past.year, past["yield"], 1)
            out.loc[g.index[i], "trend"] = slope * g.year.iloc[i] + icpt
    out["last_anom"] = out["last"] - out.groupby("dep")["base"].shift(1)
    for w in WEATHER:
        past_mean = out.groupby("dep")[w].transform(lambda s: s.shift(1).expanding(min_periods=2).mean())
        out[f"{w}_anom"] = out[w] - past_mean
    return out
