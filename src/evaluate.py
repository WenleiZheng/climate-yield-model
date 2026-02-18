# src/evaluate.py
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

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


def main():
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # Load trained model + metrics
    model = joblib.load(ARTIFACTS_DIR / "model.pkl")
    metrics_path = OUTPUTS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    # Rebuild dataset EXACTLY like train.py (including growing season + extremes + lag)
    yield_df = load_yield_xlsx(DATA_DIR / "Yield.xlsx")
    climate_df = load_climate()
    yield_df = merge_yield_with_code_dep(yield_df, climate_df).dropna(subset=["code_dep"]).copy()

    climate_features = aggregate_climate_features(
        climate_df,
        scenario="historical",
        metrics_keep=None,
        year_min=int(yield_df["year"].min()),
        year_max=int(yield_df["year"].max()),
        growing_season_months=(3, 7),
        add_extremes=True,
    )

    model_df = build_model_table(yield_df, climate_features)

    # ADD LAG FEATURES (same as train.py)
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

    # Drop rows with missing lag features
    lag_cols_to_check = [c for c in model_df.columns if c.endswith("__lag1")]
    model_df = model_df.dropna(subset=lag_cols_to_check).copy()

    feat_cols = get_feature_columns(model_df)

    # Use most recent years as evaluation set
    year_max = int(model_df["year"].max())
    eval_df = model_df[model_df["year"] >= year_max - 2].copy()
    if len(eval_df) < 50:
        eval_df = model_df.copy()

    X_eval = eval_df[feat_cols]
    y_eval = eval_df["yield"]

    # 1) Actual vs Predicted
    y_pred = model.predict(X_eval)

    plt.figure()
    plt.scatter(y_eval, y_pred)
    plt.xlabel("Actual yield")
    plt.ylabel("Predicted yield")
    plt.title("Actual vs Predicted (evaluation set)")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "fig_actual_vs_pred.png", dpi=200)
    plt.close()

    # 2) Error distribution
    err = y_pred - y_eval.values
    plt.figure()
    plt.hist(err, bins=40)
    plt.xlabel("Prediction error (y_pred - y_true)")
    plt.ylabel("Count")
    plt.title("Error Distribution")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "fig_error_hist.png", dpi=200)
    plt.close()

    # 3) Feature importance (Permutation Importance)
    X_imp = X_eval
    y_imp = y_eval
    if len(X_imp) > 2000:
        sample = eval_df.sample(n=2000, random_state=42)
        X_imp = sample[feat_cols]
        y_imp = sample["yield"]

    result = permutation_importance(
        model, X_imp, y_imp,
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    imp_df = pd.DataFrame({
        "feature": feat_cols,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    }).sort_values("importance_mean", ascending=False)

    imp_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    top = imp_df.head(20).copy()
    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"][::-1], top["importance_mean"][::-1])
    plt.xlabel("Permutation importance (mean)")
    plt.title("Top 20 Feature Importances")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "fig_feature_importance.png", dpi=200)
    plt.close()

    # 4) Error by department
    dep_err = eval_df[["nom_dep", "code_dep", "year"]].copy()
    dep_err["y_true"] = y_eval.values
    dep_err["y_pred"] = y_pred
    dep_err["abs_error"] = np.abs(dep_err["y_pred"] - dep_err["y_true"])
    dep_summary = dep_err.groupby(["nom_dep", "code_dep"], as_index=False)["abs_error"].mean()
    dep_summary = dep_summary.sort_values("abs_error", ascending=False)
    dep_summary.to_csv(OUTPUTS_DIR / "error_by_department.csv", index=False)

    print("Evaluation complete.")
    if metrics:
        print("Loaded metrics:", metrics)
    print("Saved figures and tables to outputs/.")


if __name__ == "__main__":
    main()
