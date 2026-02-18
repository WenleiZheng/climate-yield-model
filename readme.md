# Climate-Driven Yield Prediction Model (ClientCo)

This repository contains the end-to-end pipeline for a **climate-driven wheat yield prediction model** at **French department-year** level.

The model is delivered as a serialized sklearn pipeline (`artifacts/model.pkl`) and can be plugged into a Streamlit app for interactive predictions.

---

## Project structure

BCG_Strategy/
├─ Data/
│ ├─ Yield.xlsx
│ ├─ climate_data_from_1982.parquet (preferred) / .csv
├─ src/
│ ├─ load_data.py
│ ├─ feature_engineering.py
│ ├─ train.py
│ ├─ evaluate.py
├─ artifacts/
│ ├─ model.pkl # trained model (sklearn Pipeline)
├─ outputs/
│ ├─ predictions.csv
│ ├─ metrics.json
│ ├─ feature_importance.csv
│ ├─ error_by_department.csv
│ ├─ fig_actual_vs_pred.png
│ ├─ fig_error_hist.png
│ ├─ fig_feature_importance.png


---

## What the model does

**Goal:** predict wheat yield (`yield`) at department-year level using daily climate signals aggregated over the **growing season**.

### Feature engineering summary

We start from climate data in long format:

- `scenario, nom_dep, code_dep, time, year, metric, value`

We then:
1) **Filter to growing season months** (default: March–July).
2) Compute **department-year aggregations** per climate metric:
   - `mean`, `min`, `max`, `std`, `p95`
3) Add **extreme climate indicators**:
   - Heat days: temperature > 30°C
   - CDD: sum(max(temp-30,0))
   - GDD: sum(max(temp-10,0))
   - Dry days: precipitation < 1 (unit-dependent proxy)
   - Heavy rain days: precip > department-year p95
   - Total precipitation sum in season
4) Add **lag features (lag-1 year)**:
   - `yield__lag1`
   - lag-1 versions of key climate features

Note: Temperature metrics are converted from **Kelvin to Celsius** automatically in `load_data.py` when detected.

---

## Model artifact

`artifacts/model.pkl` is a trained sklearn Pipeline:

- `SimpleImputer(strategy="median")`
- `RandomForestRegressor(n_estimators=400, max_depth=10, max_features=0.8, random_state=42)`

The model expects **43 input features** with exact column names and order.

### Required input feature names (exact)

daily_maximum_near_surface_air_temperature__max
near_surface_air_temperature__max
precipitation__max
daily_maximum_near_surface_air_temperature__mean
near_surface_air_temperature__mean
precipitation__mean
daily_maximum_near_surface_air_temperature__min
near_surface_air_temperature__min
precipitation__min
daily_maximum_near_surface_air_temperature__p95
near_surface_air_temperature__p95
precipitation__p95
daily_maximum_near_surface_air_temperature__std
near_surface_air_temperature__std
precipitation__std
daily_maximum_near_surface_air_temperature__heat_days_gt30C
daily_maximum_near_surface_air_temperature__CDD_above30_sum
daily_maximum_near_surface_air_temperature__GDD_base10_sum
precipitation__dry_days_lt1
precipitation__heavy_days_gt_p95
precipitation__sum
yield__lag1
daily_maximum_near_surface_air_temperature__max__lag1
near_surface_air_temperature__max__lag1
precipitation__max__lag1
daily_maximum_near_surface_air_temperature__mean__lag1
near_surface_air_temperature__mean__lag1
precipitation__mean__lag1
daily_maximum_near_surface_air_temperature__min__lag1
near_surface_air_temperature__min__lag1
precipitation__min__lag1
daily_maximum_near_surface_air_temperature__p95__lag1
near_surface_air_temperature__p95__lag1
precipitation__p95__lag1
daily_maximum_near_surface_air_temperature__std__lag1
near_surface_air_temperature__std__lag1
precipitation__std__lag1
daily_maximum_near_surface_air_temperature__heat_days_gt30C__lag1
daily_maximum_near_surface_air_temperature__CDD_above30_sum__lag1
daily_maximum_near_surface_air_temperature__GDD_base10_sum__lag1
precipitation__dry_days_lt1__lag1
precipitation__heavy_days_gt_p95__lag1
precipitation__sum__lag1


---

## How to train and evaluate

From the project root:

```bash
python -m src.train
python -m src.evaluate
Outputs are written to outputs/ and the model is saved to artifacts/model.pkl.