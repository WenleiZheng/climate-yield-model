"""Score baselines and models walk-forward on data/wheat_department_year.csv (no download needed)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from yieldmodel.evaluate import BASELINES, models, walk_forward, year_bootstrap_diff, yearly_mae  # noqa: E402
from yieldmodel.features import add_history  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEST_YEARS = range(2017, 2026)  # the first year with three earlier years of usable training rows


def main() -> None:
    table = add_history(pd.read_csv(ROOT / "data" / "wheat_department_year.csv", dtype={"dep": str}))
    pred = walk_forward(table, TEST_YEARS)
    by_year = yearly_mae(pred)
    names = [*BASELINES, *models()]
    error = pred[names].sub(pred["yield"], axis=0)
    overall = {n: {"mae": float(error[n].abs().mean()), "rmse": float((error[n] ** 2).mean() ** 0.5)} for n in names}
    best_baseline = min(BASELINES, key=lambda n: overall[n]["mae"])
    results = {
        "rows": int(len(pred)),
        "departments": int(pred.dep.nunique()),
        "test_years": [int(y) for y in by_year.index],
        "mean_yield_t_ha": float(pred["yield"].mean()),
        "overall": overall,
        "best_baseline": best_baseline,
        "mae_by_year": {str(y): row.to_dict() for y, row in by_year.iterrows()},
        "vs_best_baseline": {n: year_bootstrap_diff(by_year, n, best_baseline) for n in models()},
        "weather_vs_history_only": year_bootstrap_diff(by_year, "Ridge, history + weather", "Ridge, history only"),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(9, 4))
    for name, style in [(best_baseline, "k--"), ("Ridge, history only", "o-"), ("Ridge, history + weather", "s-"),
                        ("Random forest, history + weather", "^-")]:
        ax.plot(by_year.index, by_year[name], style, label=name)
    ax.set_ylabel("mean absolute error (t/ha)")
    ax.set_title("Error by test year (each model fitted on earlier years only)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "mae_by_year.png", dpi=130)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
