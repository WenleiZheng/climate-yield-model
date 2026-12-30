"""Walk-forward evaluation: to predict year T, fit on years before T only."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import WEATHER

WEATHER_ANOM = [f"{w}_anom" for w in WEATHER]
BASELINES = {
    "Last year": "last",
    "Mean of last 5 years": "base",
    "Mean of all earlier years": "expanding",
    "Department linear trend": "trend",
}


def models() -> dict:
    """Fixed settings, chosen before scoring and not tuned. All predict the departure from `base`."""
    return {
        "Ridge, history only": (make_pipeline(StandardScaler(), Ridge(alpha=10.0)), ["last_anom"]),
        "Ridge, history + weather": (make_pipeline(StandardScaler(), Ridge(alpha=10.0)), ["last_anom", *WEATHER_ANOM]),
        "Random forest, history + weather": (
            RandomForestRegressor(n_estimators=300, min_samples_leaf=10, max_features=0.5, random_state=0, n_jobs=-1),
            ["last_anom", *WEATHER_ANOM],
        ),
    }


def walk_forward(table: pd.DataFrame, test_years) -> pd.DataFrame:
    """Predictions for every department and test year, one column per baseline and model."""
    needed = ["yield", "base", "expanding", "trend", "last", "last_anom", *WEATHER_ANOM]
    d = table.dropna(subset=needed)
    out = []
    for year in test_years:
        train, test = d[d.year < year], d[d.year == year]
        pred = test[["dep", "year", "yield"]].copy()
        for name, col in BASELINES.items():
            pred[name] = test[col]
        for name, (model, cols) in models().items():
            model.fit(train[cols], train["yield"] - train["base"])
            pred[name] = test["base"] + model.predict(test[cols])
        out.append(pred)
    return pd.concat(out, ignore_index=True)


def yearly_mae(pred: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in pred.columns if c not in ("dep", "year", "yield")]
    err = pred[cols].sub(pred["yield"], axis=0).abs()
    return err.groupby(pred["year"]).mean()


def year_bootstrap_diff(by_year: pd.DataFrame, a: str, b: str, n_boot: int = 10000, seed: int = 0) -> dict:
    """MAE(a) - MAE(b), resampling whole years: departments share the weather, so rows are not independent."""
    diff = (by_year[a] - by_year[b]).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.choice(diff, (n_boot, len(diff))).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci": [float(lo), float(hi)], "years_a_better": int((diff < 0).sum())}
