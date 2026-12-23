"""Validate block records, estimate paired differences and draw report figures."""

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t

from .benchmark import BLOCK, FIXED, HORIZON, PHASES, POLICIES, RESULTS, SEEDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {"BOB": "#082F52", "A": "#008574", "B": "#CA531E",
          "C": "#7853AD", "Uniform": "#6A7886"}
LABELS = {"BOB": "BOB", "A": "A  (20, 0.2)", "B": "B  (30, 0.5)",
          "C": "C  (100, 1.0)", "Uniform": "Uniform blocks"}
TIMES = np.arange(0, HORIZON + 1, BLOCK)


def read_panel(phase):
    records = pd.read_csv(RESULTS / f"phase_{phase}.csv")
    expected = pd.MultiIndex.from_product(
        [SEEDS, POLICIES, TIMES[1:]], names=["seed", "policy", "round"]
    )
    indexed = records.set_index(expected.names)
    if not indexed.index.is_unique:
        raise ValueError(f"Duplicate block records for phase {phase}")
    df = indexed.reindex(expected)
    if len(records) != len(expected) or df.isna().any().any():
        raise ValueError(f"Incomplete or unexpected records for phase {phase}")
    if not df.config.isin(FIXED).all() or not df.successes.between(0, BLOCK).all():
        raise ValueError("Invalid block configuration or success count.")
    panel = {}
    for policy in POLICIES:
        rows = df.xs(policy, level="policy")
        if policy in FIXED and not rows.config.eq(policy).all():
            raise ValueError("Fixed policy changed configuration.")
        curves = rows.regret.unstack("round").to_numpy()
        panel[policy] = np.column_stack((np.zeros(len(SEEDS)), curves))
        increments = np.diff(panel[policy], axis=1)
        if not ((increments >= 0) & (increments <= BLOCK)).all():
            raise ValueError("Regret increment outside the possible range.")
    return panel


def interval(x):
    """Pointwise two-sided 95% Student intervals across independent seeds."""
    mean = x.mean(axis=0)
    radius = t.ppf(0.975, len(x) - 1) * x.std(axis=0, ddof=1) / np.sqrt(len(x))
    return mean, mean - radius, mean + radius


def summarize(panels):
    rows = []
    for phase, panel in panels.items():
        for label, curves in panel.items():
            mean, low, high = interval(curves[:, -1])
            paired = interval(panel["BOB"][:, -1] - curves[:, -1])
            rows.append([phase, label, mean, low, high, *paired])
    table = pd.DataFrame(rows, columns=[
        "phase_length", "policy", "mean_regret", "low95", "high95",
        "bob_minus_policy", "paired_low95", "paired_high95",
    ])
    table.to_csv(RESULTS / "summary.csv", index=False, float_format="%.5f",
                 lineterminator="\n")
    print(table.round(2).to_string(index=False))


def save_figure(fig, name):
    folder = RESULTS / "figures"
    folder.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{extension}", dpi=185, bbox_inches="tight",
                    metadata={"CreationDate": None} if extension == "pdf" else {})
    plt.close(fig)


def draw(panels):
    plt.rcParams.update({
        "font.size": 10, "text.color": "#18324B", "axes.labelcolor": "#18324B",
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlepad": 11,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "axes.edgecolor": "#A1B3C0", "xtick.color": "#445D70", "ytick.color": "#445D70",
    })
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharey=True)
    handles = {}
    for ax, (phase, panel) in zip(axes, panels.items()):
        ax.set_title(f"Change every {phase} rounds", loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE7EE", linewidth=0.7)
        for label in ("Uniform", "C", "A", "B", "BOB"):
            mean, low, high = interval(panel[label])
            ax.fill_between(TIMES, low, high, color=COLORS[label], alpha=0.18, lw=0)
            handles[label], = ax.plot(
                TIMES, mean, color=COLORS[label], label=LABELS[label],
                lw=2.2 if label == "BOB" else 1.65,
                ls={"BOB": (0, (4, 2.0)), "C": "-."}.get(label, "-"),
            )
        ax.set_xticks([0, 2500, 5000, 7500, 10000], ["0", "2.5k", "5k", "7.5k", "10k"])
        ax.set(xlim=(0, HORIZON), ylim=(0, None))
    axes[0].set_ylabel("Cumulative regret")
    fig.subplots_adjust(bottom=0.29, wspace=0.14)
    fig.text(0.52, 0.14, "Round", ha="center")
    fig.legend(handles=[handles[k] for k in POLICIES], loc="lower center",
               ncol=5, frameon=False, columnspacing=1.7)
    save_figure(fig, "regret")

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.9), sharey=True, sharex=True)
    for ax, (phase, panel) in zip(axes, panels.items()):
        ax.set_title(f"Change every {phase} rounds", loc="left")
        ax.axvline(0, color="#546D82", lw=1, ls="--")
        ax.grid(axis="y", color="#E1E9EF")
        for y, label in enumerate(reversed(POLICIES[1:])):
            delta = panel["BOB"][:, -1] - panel[label][:, -1]
            mean, low, high = interval(delta)
            ax.errorbar(mean, y, xerr=high - mean, fmt="o", markersize=6,
                        color=COLORS[label], capsize=4, lw=2)
        ax.set_yticks(range(4), [LABELS[k] for k in reversed(POLICIES[1:])])
        ax.set_ylim(-0.55, 3.55)
        ax.locator_params(axis="x", nbins=5)
    fig.subplots_adjust(left=0.16, bottom=0.23, wspace=0.13)
    fig.text(0.53, 0.025, "BOB minus comparator at round 10,000   (negative favors BOB)",
             ha="center")
    save_figure(fig, "paired")


if __name__ == "__main__":
    panels = {phase: read_panel(phase) for phase in PHASES}
    summarize(panels)
    draw(panels)
