"""Draw the README figures from the committed results/ tables.

    pip install -e ".[figures]"
    python scripts/make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "img"

SERIES = [(c, t) for t in ("load_mw", "price_eur_mwh") for c in ("de", "fr", "es", "nl")]
LABELS = {"load_mw": "load", "price_eur_mwh": "price"}
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
PUBLISHED = {"load_mw": "aci", "price_eur_mwh": "cqr"}  # the intervals the live app shows
ACI_GAMMA = 0.005

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "legend.frameon": False,
    }
)


def _rows(ax):
    names = [f"{c.upper()} {LABELS[t]}" for c, t in SERIES]
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def skill() -> None:
    ci = pd.read_csv(RESULTS / "skill_ci.csv").set_index(["country", "target", "model"])
    models = [("mstl", "MSTL", MUTED), ("lgbm_noweather", "LightGBM, no weather", ORANGE), ("lgbm", "LightGBM", BLUE)]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, (model, label, color) in enumerate(models):
        offset = (k - 1) * 0.22
        for i, (c, t) in enumerate(SERIES):
            r = ci.loc[c, t, model]
            ax.plot([r["ci7_lo"], r["ci7_hi"]], [i + offset] * 2, color=color, linewidth=2, solid_capstyle="round")
            ax.plot(r["skill_%"], i + offset, "o", color=color, markersize=6, label=label if i == 0 else None)
    ax.axvline(0, color=MUTED, linewidth=1)
    _rows(ax)
    ax.set_xlabel("% lower MAE than same hour last week (95% block-bootstrap interval)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "skill.png", dpi=150, facecolor="white")


def coverage() -> None:
    iv = pd.read_csv(RESULTS / "intervals.csv").set_index(["country", "target", "method", "gamma"])
    methods = [("qr", "Quantile regression", ORANGE), ("empirical", "Past errors", MUTED), (None, "Conformal (published)", BLUE)]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, (method, label, color) in enumerate(methods):
        offset = (k - 1) * 0.22
        for i, (c, t) in enumerate(SERIES):
            key = (c, t, method, 0.0) if method else (c, t, PUBLISHED[t], ACI_GAMMA)
            ax.plot(iv.loc[key, "coverage_90_%"], i + offset, "o", color=color, markersize=6, label=label if i == 0 else None)
    ax.axvline(90, color=INK, linewidth=1, linestyle="--")
    ax.text(90.3, len(SERIES) - 0.6, "target 90%", color=INK, fontsize=9, va="bottom")
    _rows(ax)
    ax.set_xlabel("Share of test-year hours inside the 90% range (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "coverage.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    skill()
    coverage()
