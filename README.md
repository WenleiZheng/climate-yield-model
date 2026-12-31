# Do weather features beat a naive baseline for French wheat yields?

![ci](https://github.com/WenleiZheng/climate-yield-model/actions/workflows/ci.yml/badge.svg)

A walk-forward test of soft wheat yield models at French department level, on public data: each year is predicted by models fitted on earlier years only, and compared with baselines that need no model at all.

![Bar chart of mean absolute error by method: the random forest with weather is only marginally ahead of the department mean of all earlier years](results/mae_by_method.png)

## In 30 seconds

| | |
|---|---|
| **Problem** | Do weather features predict French department wheat yields better than a naive baseline? |
| **Approach** | Walk-forward test on public data, 2017 to 2025, with a bootstrap over years. |
| **Finding** | The random forest beats the best baseline by 0.006 t/ha, which is no evidence of skill. |
| **Limit** | Sixteen years of yields, and weather up to 31 July, so not a forecast. |

## Result: not convincingly

Mean absolute error over 2017 to 2025 (594 department-years, 66 departments, mean yield 6.7 t/ha):

| Method | MAE (t/ha) | RMSE (t/ha) |
|---|---|---|
| Random forest, history + weather | 0.528 | 0.674 |
| **Baseline: department mean of all earlier years** | **0.535** | 0.675 |
| Baseline: mean of last 5 years | 0.582 | 0.730 |
| Ridge, history + weather | 0.613 | 0.766 |
| Baseline: department linear trend | 0.663 | 0.812 |
| Ridge, history only | 0.713 | 0.972 |
| Baseline: last year's yield | 0.973 | 1.218 |

The random forest beats the best baseline by 0.006 t/ha, with a 95% interval of -0.13 to +0.12 (bootstrap over years), and wins in 5 of 9 years. That is no evidence of skill.

![Error by year](results/mae_by_year.png)

Weather does help in some years. In 2024, the worst year for the best baseline (error 1.00 t/ha), ridge with weather features had 0.61. In 2022 and 2023 the same model was clearly worse. Adding weather to the ridge model lowers its average error by 0.10 t/ha, but the interval (-0.37 to +0.13) includes zero, and the whole average gain comes from 2017 alone (error 0.70 against 1.69): over 2018 to 2025 the model with weather is 0.01 t/ha worse on average.

## How it works

- **Yields:** [Agreste, Statistique agricole annuelle](https://agreste.agriculture.gouv.fr/agreste-web/disaron/SAA-SeriesLongues/detail/) (French Ministry of Agriculture, Licence Ouverte), 2010 to 2025. Departments with at least 10,000 ha of soft wheat on average in 2010-2015.
- **Weather:** [NASA POWER](https://power.larc.nasa.gov/) daily maximum temperature, rain and solar radiation at each department's area-weighted centre ([geo.api.gouv.fr](https://geo.api.gouv.fr/)).
- **Features:** seven seasonal aggregates from October to July (spring and early-summer temperature, heat days, winter, spring and May-June rain, May-June radiation), each as a departure from that department's mean over earlier years.
- **Target for the models:** departure from the department's previous five-year mean.
- **Scoring:** for year T, fit on years before T. Departments in the same year share the weather, so uncertainty comes from resampling years, not rows.

## Run it

Python 3.10 or newer. The processed table is committed, so scoring needs no download.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && pytest
python scripts/evaluate.py          # results/results.json and results/mae_by_year.png

pip install -e ".[data]"            # only to rebuild the table from the sources
python scripts/build_dataset.py
```

The tests check that changing the test year or later years cannot change a prediction or a history feature, that a planted weather effect is found, and that season windows are assigned to the right harvest year.

## Design decisions

- **Baselines first.** A model is only interesting if it beats the historical mean.
- **Fixed model settings and features.** With nine test years, tuning on them would fit noise.
- **Anomalies, not levels.** Levels mostly tell the model which department it is looking at.

## Limitations

- This is an estimate at harvest, not a forecast: it uses weather up to 31 July of the harvest year.
- Sixteen years of yields is very little. The first test year trains on only three usable years.
- One grid point per department, and fixed calendar windows in place of crop growth stages. No soil, variety, management or disease data.
- Rain that falls as a few storms or at harvest is only partly visible in seasonal totals.
- An earlier version of this repository expected local data files that were never committed and reported no results. This version replaces it with public sources and a new pipeline.
