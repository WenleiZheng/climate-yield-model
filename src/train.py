# src/train.py
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from src.load_data import load_climate, load_yield_xlsx, merge_yield_with_code_dep
from src.feature_engineering import (
    aggregate_climate_features,
    build_model_table,
    add_lag_features,
    get_feature_columns,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "Data"


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred) -> float:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100.0)


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    yield_df = load_yield_xlsx(DATA_DIR / "Yield.xlsx")
    climate_df = load_climate()

    # attach code_dep
    yield_df = merge_yield_with_code_dep(yield_df, climate_df).dropna(subset=["code_dep"]).copy()

    print("Generating climate features (growing season + extremes)...")
    climate_features = aggregate_climate_features(
        climate_df,
        scenario="historical",
        metrics_keep=None,
        year_min=int(yield_df["year"].min()),
        year_max=int(yield_df["year"].max()),
        growing_season_months=(3, 7),  # <-- can be modifed, for example (4,9)
        add_extremes=True,
    )

    print("Building modeling table...")
    model_df = build_model_table(yield_df, climate_features)

    # add lag features (lag-1)
    print("Adding lag features (lag-1)...")
    model_df = add_lag_features(
        model_df,
        lag_years=1,
        add_yield_lag=True,
        lag_feature_prefixes=[
            "daily_maximum_near_surface_air_temperature",
            "near_surface_air_temperature",
            "precipitation",
        ],
    )

    # drop rows where lag is missing (first year per dep)
    lag_cols_to_check = [c for c in model_df.columns if c.endswith("__lag1")]
    model_df = model_df.dropna(subset=lag_cols_to_check).copy()

    feature_cols = get_feature_columns(model_df)
    target_col = "yield"
    if len(feature_cols) == 0:
        raise ValueError("No features generated. Check feature_engineering.py outputs.")

    print(f"Total rows: {len(model_df)} | Features: {len(feature_cols)}")

    # time split (keep your logic; you can adjust)
    train_df = model_df[model_df["year"] <= 2014].copy()
    test_df = model_df[model_df["year"] > 2014].copy()
    if len(test_df) == 0:
        test_df = train_df.copy()

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    # pipeline
    base_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(random_state=42, n_jobs=-1)),
    ])

    # ---- Randomized hyperparameter search ----
    # TimeSeriesSplit on training set (sorted by year)
    train_df_sorted = train_df.sort_values(["year", "code_dep"]).copy()
    X_train_sorted = train_df_sorted[feature_cols]
    y_train_sorted = train_df_sorted[target_col]

    tscv = TimeSeriesSplit(n_splits=5)

    param_distributions = {
        "rf__n_estimators": [400, 600, 800],
        "rf__max_depth": [10, 14, 18, None],
        "rf__min_samples_leaf": [1, 2, 3, 5],
        "rf__min_samples_split": [2, 5, 10],
        "rf__max_features": ["sqrt", 0.5, 0.8],
        "rf__bootstrap": [True],
    }

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=20,                  # <-- 想更强就改 40（会更慢）
        scoring="neg_mean_absolute_percentage_error",
        cv=tscv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    print("Tuning hyperparameters (RandomizedSearchCV)...")
    search.fit(X_train_sorted, y_train_sorted)

    best_model = search.best_estimator_
    print("Best params:", search.best_params_)

    print("Evaluating on test...")
    y_pred = best_model.predict(X_test)

    metrics = {
        "rmse": rmse(y_test, y_pred),
        "mape": mape(y_test, y_pred),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "best_params": search.best_params_,
        "feature_count": int(len(feature_cols)),
        "growing_season_months": [3, 7],
        "lag_years": 1,
    }

    print("Metrics:", metrics)

    # save model
    joblib.dump(best_model, ARTIFACTS_DIR / "model.pkl")

    # save predictions
    pred_df = test_df[["nom_dep", "code_dep", "year"]].copy()
    pred_df["y_true"] = y_test.values
    pred_df["y_pred"] = y_pred
    pred_df["error"] = pred_df["y_pred"] - pred_df["y_true"]
    pred_df.to_csv(OUTPUTS_DIR / "predictions.csv", index=False)

    # save metrics
    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete. Model saved to artifacts/model.pkl")


if __name__ == "__main__":
    main()
