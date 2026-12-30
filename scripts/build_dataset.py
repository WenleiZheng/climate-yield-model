"""Download the public sources and write data/wheat_department_year.csv.

Yields: Agreste, Statistique agricole annuelle (French Ministry of Agriculture).
Weather: NASA POWER daily data at each department's area-weighted centre.
Centres: geo.api.gouv.fr.
"""

import json
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from yieldmodel.features import season_features

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
AGRESTE = (
    "https://agreste.agriculture.gouv.fr/agreste-web/download/publication/publie/SAA-SeriesLongues/"
    + urllib.parse.quote("SériesLongues_2010-2025_DonneesDefintives-DépartementalesRégionales.zip")
)
XLSX = "SAA_2010-2025_definitives_donnees_departementales_AGRESTE.xlsx"
COMMUNES = "https://geo.api.gouv.fr/communes?fields=codeDepartement,centre,surface"
POWER = (
    "https://power.larc.nasa.gov/api/temporal/daily/point?community=AG&format=JSON"
    "&parameters=T2M_MAX,PRECTOTCORR,ALLSKY_SFC_SW_DWN&start=20091001&end=20250731"
)
MIN_HECTARES = 10_000  # average 2010-2015 area, so the choice does not look at test years


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    return path


def yields() -> pd.DataFrame:
    zipfile.ZipFile(fetch(AGRESTE, RAW / "saa.zip")).extract(XLSX, RAW)
    df = pd.read_excel(RAW / XLSX, sheet_name="COP", header=5)
    df = df[df.LIB_SAA.str.startswith("03 - Total blé tendre", na=False)].copy()
    df["dep"] = df.LIB_DEP.str.split(" - ").str[0].str.lstrip("0").str.zfill(2)
    area = df[[f"SURF_{y}" for y in range(2010, 2016)]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    df = df[area >= MIN_HECTARES]
    rows = []
    for year in range(2010, 2026):
        quintals = pd.to_numeric(df[f"REND_{year}"], errors="coerce")
        rows.append(pd.DataFrame({"dep": df.dep, "year": year, "yield": quintals / 10}))  # t/ha
    out = pd.concat(rows)
    return out[out["yield"] > 0]


def centres() -> dict:
    communes = pd.DataFrame(json.loads(fetch(COMMUNES, RAW / "communes.json").read_text()))
    communes = communes.dropna(subset=["centre", "surface", "codeDepartement"])
    out = {}
    for dep, g in communes.groupby("codeDepartement"):
        xy = np.array([c["coordinates"] for c in g.centre])
        out[dep] = np.average(xy, axis=0, weights=g.surface)
    return out


def weather(dep: str, lon: float, lat: float) -> pd.DataFrame:
    path = RAW / "power" / f"{dep}.json"
    if not path.exists():
        fetch(f"{POWER}&longitude={lon:.3f}&latitude={lat:.3f}", path)
        time.sleep(1)  # be polite to a free service
    p = json.loads(path.read_text())["properties"]["parameter"]
    daily = pd.DataFrame(p).rename(columns={"T2M_MAX": "tmax", "PRECTOTCORR": "rain", "ALLSKY_SFC_SW_DWN": "sun"})
    daily.index = pd.to_datetime(daily.index, format="%Y%m%d")
    return daily.mask(daily <= -999)


def main() -> None:
    y = yields()
    where = centres()
    features = []
    for dep in sorted(y.dep.unique()):
        f = season_features(weather(dep, *where[dep]))
        features.append(f.assign(dep=dep))
        print(dep, len(f), flush=True)
    table = y.merge(pd.concat(features), on=["dep", "year"], how="inner").sort_values(["dep", "year"])
    table.round(3).to_csv(ROOT / "data" / "wheat_department_year.csv", index=False)
    print(table.shape, table.dep.nunique(), "departments")


if __name__ == "__main__":
    main()
