# src/load_data.py
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data"


def _detect_yield_columns(df: pd.DataFrame) -> dict:
    """
    Yield.xlsx often contains extra blocks / summaries.
    We try to auto-detect the main table columns.
    Returns a mapping: {"dep": ..., "year": ..., "yield": ... , "area": ..., "production": ...}
    """
    cols = [c.strip() for c in df.columns]
    lower = {c: str(c).strip().lower() for c in cols}

    def find_any(patterns):
        for c, lc in lower.items():
            for p in patterns:
                if re.search(p, lc):
                    return c
        return None

    dep = find_any([r"dep", r"department", r"nom_dep", r"departement"])
    year = find_any([r"year", r"année", r"annee"])
    yld = find_any([r"\byield\b", r"rendement"])
    area = find_any([r"\barea\b", r"surface"])
    prod = find_any([r"production", r"prod"])

    # Fallbacks: common names
    mapping = {"dep": dep, "year": year, "yield": yld, "area": area, "production": prod}
    return mapping


def load_yield_xlsx(path: Optional[str | Path] = None) -> pd.DataFrame:
    """
    Load Yield.xlsx and return a clean department-year table with:
    - nom_dep (department name)
    - year
    - yield
    - area (optional)
    - production (optional)
    """
    if path is None:
        path = DATA_DIR / "Yield.xlsx"
    path = Path(path)

    df = pd.read_excel(path, engine="openpyxl")
    # drop fully empty rows/cols
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")

    mapping = _detect_yield_columns(df)

    if mapping["dep"] is None or mapping["year"] is None or mapping["yield"] is None:
        raise ValueError(
            "Could not detect required columns in Yield.xlsx. "
            "Please rename columns to include department/year/yield."
        )

    keep_cols = [mapping["dep"], mapping["year"], mapping["yield"]]
    if mapping["area"] is not None:
        keep_cols.append(mapping["area"])
    if mapping["production"] is not None:
        keep_cols.append(mapping["production"])

    out = df[keep_cols].copy()
    out.columns = ["nom_dep", "year", "yield"] + (
        ["area"] if mapping["area"] is not None else []
    ) + (["production"] if mapping["production"] is not None else [])

    # basic cleaning
    out["nom_dep"] = out["nom_dep"].astype(str).str.strip()
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out["yield"] = pd.to_numeric(out["yield"], errors="coerce")

    if "area" in out.columns:
        out["area"] = pd.to_numeric(out["area"], errors="coerce")
    if "production" in out.columns:
        out["production"] = pd.to_numeric(out["production"], errors="coerce")

    out = out.dropna(subset=["nom_dep", "year", "yield"])
    out["year"] = out["year"].astype(int)

    # remove duplicates by taking mean (rare)
    out = out.groupby(["nom_dep", "year"], as_index=False).mean(numeric_only=True)

    return out


def load_climate(path: Optional[str | Path] = None) -> pd.DataFrame:
    """
    Load climate dataset (prefer parquet).
    Expected columns:
    scenario, nom_dep, code_dep, time, year, metric, value

    Returns a cleaned dataframe with proper dtypes.
    """
    if path is None:
        # prefer parquet if exists
        pq = DATA_DIR / "climate_data_from_1982.parquet"
        csv = DATA_DIR / "climate_data_from_1982.csv"
        path = pq if pq.exists() else csv

    path = Path(path)

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported climate file type: {path.suffix}")

    # standardize column names
    df.columns = [str(c).strip() for c in df.columns]

    required = {"scenario", "nom_dep", "code_dep", "time", "metric", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Climate data missing columns: {missing}")

    # parse datetime
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    # year: use provided or derive
    if "year" not in df.columns:
        df["year"] = df["time"].dt.year
    else:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        # fill missing from time
        df.loc[df["year"].isna(), "year"] = df.loc[df["year"].isna(), "time"].dt.year

    df["year"] = df["year"].astype("Int64")

    # keep historical by default (you can change later)
    # we'll filter in training script, but ensure scenario is string
    df["scenario"] = df["scenario"].astype(str).str.strip()

    # code_dep should keep leading zeros
    df["code_dep"] = df["code_dep"].astype(str).str.zfill(2)

    df["nom_dep"] = df["nom_dep"].astype(str).str.strip()
    df["metric"] = df["metric"].astype(str).str.strip()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    df = df.dropna(subset=["nom_dep", "code_dep", "time", "year", "metric", "value"])

    # basic unit handling: temperature metrics look like Kelvin (~270-310)
    # Convert to Celsius if metric contains 'temperature' and values look like Kelvin
    temp_mask = df["metric"].str.contains("temperature", case=False, na=False)
    if temp_mask.any():
        # heuristic: if median > 100, likely Kelvin
        median_temp = df.loc[temp_mask, "value"].median()
        if median_temp > 100:
            df.loc[temp_mask, "value"] = df.loc[temp_mask, "value"] - 273.15

    return df


def merge_yield_with_code_dep(
    yield_df: pd.DataFrame, climate_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Yield.xlsx might not include code_dep, but climate has code_dep.
    We'll create a mapping nom_dep -> most common code_dep from climate, then merge.
    """
    mapping = (
        climate_df.groupby(["nom_dep", "code_dep"])
        .size()
        .reset_index(name="n")
        .sort_values(["nom_dep", "n"], ascending=[True, False])
        .drop_duplicates("nom_dep")[["nom_dep", "code_dep"]]
    )
    out = yield_df.merge(mapping, on="nom_dep", how="left")
    return out
