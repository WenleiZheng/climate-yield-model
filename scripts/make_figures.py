"""Draw the README's top figure from results/results.json: python scripts/make_figures.py (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c4c4c4", "#191919", "#666666"


def main():
    results = json.loads((ROOT / "results" / "results.json").read_text())
    best = results["best_baseline"]
    forest = "Random forest, history + weather"
    gap = results["vs_best_baseline"][forest]
    ranked = sorted(results["overall"].items(), key=lambda item: item[1]["mae"], reverse=True)
    plt.rcParams.update({"font.size": 11, "text.color": INK, "xtick.color": MUTED, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (name, score) in enumerate(ranked):
        colour = BLUE if name == forest else ORANGE if name == best else GREY
        ax.barh(i, score["mae"], color=colour, height=0.66)
        ax.text(score["mae"] + 0.01, i, f"{score['mae']:.3f}", va="center", fontsize=10)
    ax.set_yticks(range(len(ranked)), [f"Baseline: {n}" if n not in results["vs_best_baseline"] else n
                                       for n, _ in ranked])
    ax.set_xlim(0, 1.08)
    first, last = results["test_years"][0], results["test_years"][-1]
    ax.set_xlabel(f"mean absolute error {first}-{last}, t/ha (lower is better)\n"
                  f"random forest minus best baseline: {gap['mean']:+.3f}, "
                  f"95% interval {gap['ci'][0]:+.2f} to {gap['ci'][1]:+.2f}", color=MUTED)
    fig.suptitle("Weather models do not convincingly beat a historical mean", x=0.015, ha="left",
                 fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "mae_by_method.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
