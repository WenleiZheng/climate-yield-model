# src/feature_engineering.py
from __future__ import annotations

from typing import List, Optional, Dict, Tuple
import numpy as np
import pandas as pd


def _safe_colname(s: str) -> str:
    return str(s).strip().replace(" ", "_")


def aggregate_climate_features(
    climate_df: pd.DataFrame,
    scenario: str = "historical",
    metrics_keep: Optional[List[str]] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    growing_season_months: Tuple[int, int] = (3, 7),  # <-- growth season：3~7 （March to July,can be modified）
    add_extremes: bool = True,
    temp_metric_candidates: Optional[List[str]] = None,
    precip_metric_candidates: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Input (long daily):
      scenario, nom_dep, code_dep, time, year, metric, value

    Output (dep-year wide):
      code_dep, nom_dep, year,
      <metric>__mean/__min/__max/__std/__p95 (生长季)
      + 极端变量（可选）
    """
    df = climate_df.copy()

    # scenario
    df = df[df["scenario"].astype(str) == scenario].copy()

    # year filters
    if year_min is not None:
        df = df[df["year"] >= year_min]
    if year_max is not None:
        df = df[df["year"] <= year_max]

    # metric filter
    if metrics_keep is not None and len(metrics_keep) > 0:
        df = df[df["metric"].isin(metrics_keep)].copy()

    # month filter (growing season)
    df["month"] = pd.to_datetime(df["time"], errors="coerce").dt.month
    m1, m2 = growing_season_months
    df = df[df["month"].between(m1, m2)].copy()

    # base aggregations
    gcols = ["code_dep", "nom_dep", "year", "metric"]

    def p95(x):
        return np.nanpercentile(x, 95)

    agg = (
        df.groupby(gcols)["value"]
        .agg(["mean", "min", "max", "std", p95])
        .reset_index()
        .rename(columns={"p95": "p95"})
    )

    feats = agg.pivot_table(
        index=["code_dep", "nom_dep", "year"],
        columns="metric",
        values=["mean", "min", "max", "std", "p95"],
    )
    feats.columns = [f"{_safe_colname(metric)}__{stat}" for stat, metric in feats.columns]
    feats = feats.reset_index()

    # std NaN -> 0
    std_cols = [c for c in feats.columns if c.endswith("__std")]
    feats[std_cols] = feats[std_cols].fillna(0.0)

    # -------------------------
    # Extreme features (optional)
    # -------------------------
    if add_extremes:
        if temp_metric_candidates is None:
            temp_metric_candidates = [
                "daily_maximum_near_surface_air_temperature",
                "near_surface_air_temperature",
            ]
        if precip_metric_candidates is None:
            precip_metric_candidates = [
                "precipitation",
            ]

        # pick available metrics
        available_metrics = set(df["metric"].unique())

        temp_metric = next((m for m in temp_metric_candidates if m in available_metrics), None)
        precip_metric = next((m for m in precip_metric_candidates if m in available_metrics), None)

        extreme_parts = []

        # --- Temperature extremes ---
        if temp_metric is not None:
            dft = df[df["metric"] == temp_metric].copy()

            # Heat days: > 30C
            heat_days = (
                dft.assign(is_heat=(dft["value"] > 30).astype(int))
                .groupby(["code_dep", "nom_dep", "year"])["is_heat"]
                .sum()
                .reset_index(name=f"{_safe_colname(temp_metric)}__heat_days_gt30C")
            )
            extreme_parts.append(heat_days)

            # CDD: cooling degree days above 30C (stress proxy)
            cdd = (
                dft.assign(cdd=np.clip(dft["value"] - 30.0, 0, None))
                .groupby(["code_dep", "nom_dep", "year"])["cdd"]
                .sum()
                .reset_index(name=f"{_safe_colname(temp_metric)}__CDD_above30_sum")
            )
            extreme_parts.append(cdd)

            # GDD: growing degree days base 10C
            gdd = (
                dft.assign(gdd=np.clip(dft["value"] - 10.0, 0, None))
                .groupby(["code_dep", "nom_dep", "year"])["gdd"]
                .sum()
                .reset_index(name=f"{_safe_colname(temp_metric)}__GDD_base10_sum")
            )
            extreme_parts.append(gdd)

        # --- Precipitation extremes ---
        if precip_metric is not None:
            dfp = df[df["metric"] == precip_metric].copy()

            # Dry days: precip < 1 (unit depends; still useful as proxy)
            dry_days = (
                dfp.assign(is_dry=(dfp["value"] < 1).astype(int))
                .groupby(["code_dep", "nom_dep", "year"])["is_dry"]
                .sum()
                .reset_index(name=f"{_safe_colname(precip_metric)}__dry_days_lt1")
            )
            extreme_parts.append(dry_days)

            # Heavy rain days: precip > p95 within each dep-year (relative extreme)
            # compute p95 per dep-year
            p95_by_group = (
                dfp.groupby(["code_dep", "nom_dep", "year"])["value"]
                .quantile(0.95)
                .reset_index(name="p95")
            )
            dfp2 = dfp.merge(p95_by_group, on=["code_dep", "nom_dep", "year"], how="left")
            heavy_days = (
                dfp2.assign(is_heavy=(dfp2["value"] > dfp2["p95"]).astype(int))
                .groupby(["code_dep", "nom_dep", "year"])["is_heavy"]
                .sum()
                .reset_index(name=f"{_safe_colname(precip_metric)}__heavy_days_gt_p95")
            )
            extreme_parts.append(heavy_days)

            # Total precipitation in season
            p_sum = (
                dfp.groupby(["code_dep", "nom_dep", "year"])["value"]
                .sum()
                .reset_index(name=f"{_safe_colname(precip_metric)}__sum")
            )
            extreme_parts.append(p_sum)

        # Merge extreme features
        if len(extreme_parts) > 0:
            ext = extreme_parts[0]
            for part in extreme_parts[1:]:
                ext = ext.merge(part, on=["code_dep", "nom_dep", "year"], how="outer")
            feats = feats.merge(ext, on=["code_dep", "nom_dep", "year"], how="left")

    return feats


def build_model_table(
    yield_df_with_code: pd.DataFrame,
    climate_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge yield targets with climate features by code_dep + nom_dep + year.
    Required: nom_dep, code_dep, year, yield
    """
    df = yield_df_with_code.copy()
    df["year"] = df["year"].astype(int)

    climate_features = climate_features.copy()
    climate_features["year"] = climate_features["year"].astype(int)

    merged = df.merge(
        climate_features,
        on=["code_dep", "nom_dep", "year"],
        how="inner",
    )
    merged = merged.dropna(subset=["yield"])
    return merged


def add_lag_features(
    df: pd.DataFrame,
    lag_years: int = 1,
    lag_feature_prefixes: Optional[List[str]] = None,
    add_yield_lag: bool = True,
) -> pd.DataFrame:
    """
    Add lag features within each department (code_dep).
    - lag climate features: default selects a few strongest groups via prefixes
    - lag yield: last year's yield (very powerful)

    df must contain: code_dep, year, yield, and climate feature columns.
    """
    out = df.sort_values(["code_dep", "year"]).copy()

    if add_yield_lag:
        out[f"yield__lag{lag_years}"] = out.groupby("code_dep")["yield"].shift(lag_years)

    # if not provided, lag some common groups (temperature/precip)
    if lag_feature_prefixes is None:
        lag_feature_prefixes = [
            "daily_maximum_near_surface_air_temperature",
            "near_surface_air_temperature",
            "precipitation",
        ]

    feat_cols = get_feature_columns(out)
    lag_cols = []
    for c in feat_cols:
        if any(c.startswith(pfx) for pfx in lag_feature_prefixes):
            lag_cols.append(c)

    for c in lag_cols:
        out[f"{c}__lag{lag_years}"] = out.groupby("code_dep")[c].shift(lag_years)

    return out


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    All engineered features are columns containing '__' excluding target column 'yield'
    """
    cols = []
    for c in df.columns:
        if "__" in c and c != "yield":
            cols.append(c)
    return cols
