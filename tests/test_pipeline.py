import numpy as np
import pandas as pd

from yieldmodel.evaluate import BASELINES, models, walk_forward, year_bootstrap_diff, yearly_mae
from yieldmodel.features import WEATHER, add_history, season_features


def make_table(n_dep=8, years=range(2010, 2022), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_dep):
        for y in years:
            w = {name: rng.normal() for name in WEATHER}
            yld = 7 + 0.1 * d - 0.5 * w["rain_may_jun"] + rng.normal(0, 0.1)
            rows.append({"dep": f"{d:02d}", "year": y, "yield": yld, **w})
    return pd.DataFrame(rows)


def test_history_features_ignore_current_and_later_years():
    table = make_table()
    base = add_history(table)
    changed = table.copy()
    changed.loc[changed.year >= 2018, "yield"] += 5
    after = add_history(changed)
    cols = ["last", "base", "expanding", "trend", "last_anom"]
    upto = base.year <= 2018
    pd.testing.assert_frame_equal(base.loc[upto, cols], after.loc[upto, cols])


def test_walk_forward_does_not_train_on_the_test_year_or_later():
    table = make_table()
    base = walk_forward(add_history(table), [2018])
    changed = table.copy()
    changed.loc[changed.year >= 2018, "yield"] += 5  # includes the targets of the test year
    after = walk_forward(add_history(changed), [2018])
    names = [*BASELINES, *models()]
    np.testing.assert_allclose(base[names], after[names])


def test_weather_model_finds_a_planted_effect():
    by_year = yearly_mae(walk_forward(add_history(make_table(n_dep=30)), range(2016, 2022)))
    out = year_bootstrap_diff(by_year, "Ridge, history + weather", "Ridge, history only")
    assert out["ci"][1] < 0 and out["years_a_better"] == 6


def test_season_features_cover_october_to_july_and_skip_incomplete_years():
    days = pd.date_range("2019-10-01", "2021-05-31")
    daily = pd.DataFrame({"tmax": 20.0, "rain": 1.0, "sun": 15.0}, index=days)
    daily.loc["2020-06-10", "tmax"] = 35.0
    daily.loc["2020-08-15", "rain"] = 100.0  # after harvest: belongs to no season
    f = season_features(daily)
    assert f.year.tolist() == [2020]
    row = f.iloc[0]
    assert row.rain_oct_feb == 152 and row.rain_may_jun == 61 and row.heat_days_jun_jul == 1
