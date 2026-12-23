"""Analyse the paired switching experiment and the time to a sustained lead."""

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t

from .benchmark import BLOCK, FIXED, RESULTS
from .switch_study import BIN, HORIZON, SCHEDULE, SEEDS, SEGMENTS, TARGET, lead_delay

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROBS = ["p_" + label for label in FIXED]
# Intervals (start, end] in rounds. Use one family for all six paired comparisons.
CONTRASTS = [(0, HORIZON), *SEGMENTS, *((s, s + BIN) for s, _ in SEGMENTS[1:])]


def summarize(runs, trace, resamples):
    pairs = pd.MultiIndex.from_product([SEEDS, range(BIN, HORIZON + 1, BIN)])
    actual = pd.MultiIndex.from_frame(runs[["seed", "end_round"]])
    if not actual.is_unique or len(actual) != len(pairs) or not pairs.isin(actual).all():
        raise ValueError("Expected one row per seed and 5,000-round interval")
    if not np.isfinite(runs.to_numpy()).all() or not np.isfinite(trace.to_numpy()).all():
        raise ValueError("Nonfinite observations")
    if not runs[["bob_" + j for j in FIXED]].sum(axis=1).eq(BIN // BLOCK).all():
        raise ValueError("Wrong number of block decisions")
    if not np.array_equal(trace.start_round, np.arange(1, HORIZON + 1, BLOCK)):
        raise ValueError("Missing or unordered probability trace")
    p = trace[PROBS].to_numpy()
    if (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Invalid probability distribution")

    rows = []
    for start, end in CONTRASTS:
        part = runs[(runs.end_round > start) & (runs.end_round <= end)]
        # Sum within a trajectory before estimating uncertainty across pairs.
        totals = part.groupby("seed").sum()
        scale = 10_000 / (end - start)
        delta = (totals.bob - totals.uniform) * scale
        n = len(delta)
        se = delta.std(ddof=1) / np.sqrt(n)
        margin = t.ppf(1 - 0.05 / (2 * len(CONTRASTS)), n - 1) * se
        row = dict(first_round=start + 1, last_round=end, pairs=n,
                   bob=totals.bob.mean() * scale, uniform=totals.uniform.mean() * scale,
                   difference=delta.mean(), lower=delta.mean() - margin,
                   upper=delta.mean() + margin, se=se,
                   relative_pct=100 * delta.mean() / (totals.uniform.mean() * scale),
                   wins=(delta < 0).sum())
        for label in FIXED:
            key = "reset_" + label
            row[key] = totals[key].mean() * scale
        if (start, end) in SEGMENTS:
            phase = SCHEDULE[SEGMENTS.index((start, end))][1]
            blocks = trace.iloc[start // BLOCK:end // BLOCK]
            if not blocks.phase.eq(phase).all():
                raise ValueError("Unexpected change interval")
            target = TARGET[phase]
            delay = lead_delay(blocks[PROBS].to_numpy(), FIXED.index(target))
            row.update(target=target, delay_rounds=delay,
                       lead_observed=delay is not None,
                       p_start=blocks['p_' + target].iloc[0],
                       p_end=blocks['p_' + target].iloc[-1],
                       fraction_leading_end=blocks['lead_' + target].iloc[-1])
            if start:
                sample = resamples[f"after_{start}"]
                row.update(resamples=len(sample), immediate=sample.eq(0).sum(),
                           delayed=sample.gt(0).sum(), no_lead=sample.isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def draw(runs, trace):
    """Plot block probabilities and descriptive differences in disjoint intervals."""
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.55, 3.42),
                                      height_ratios=[1.4, 1], gridspec_kw={"hspace": 0.13})
    for ax in (top, bottom):
        ax.set_xlim(0, HORIZON / 1000)
        ax.axvspan(30, 60, color="#f5efe8", lw=0)
        ax.spines[["right", "top"]].set_visible(False)
        for start, _ in SEGMENTS[1:]:
            ax.axvline(start / 1000, color="#8f8d87", lw=.65, ls="--")
    for (start, end), (_, phase) in zip(SEGMENTS, SCHEDULE):
        top.text((start + end) / 2000, .96, f"$L={phase}$",
                 transform=top.get_xaxis_transform(), ha="center", va="top")
    x = (trace.start_round - 1) / 1000
    for label, color in zip(FIXED, ["#175b97", "#63736e", "#b44913"]):
        top.plot(x, 100 * trace["p_" + label], label=label, lw=1.25, color=color)
    top.axhline(100 / 3, color="0.25", ls=":", lw=.85, label="Uniform")
    top.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0))
    top.set_ylim(31.8, 36.1)
    top.set_ylabel("Mean selection\nprobability (%)")

    # The plot uses pointwise intervals. The summary corrects six planned contrasts.
    # Show actual savings in each interval. Positive values favor BOB throughout the paper.
    d = (runs.uniform - runs.bob).groupby(runs.end_round)
    mean = d.mean()
    margin = t.ppf(.975, len(SEEDS) - 1) * d.sem()
    bottom.axhline(0, color="0.25", lw=.8)
    bottom.errorbar((mean.index - BIN / 2) / 1000, mean, yerr=margin, fmt="o",
                    ms=3.5, capsize=2, color="#243d55", lw=.95)
    bottom.set_xticks(np.arange(0, 101, 10))
    bottom.set_yticks([-4, -2, 0, 2])
    bottom.set_ylabel("Regret saved by BOB\nper 5,000 rounds")
    bottom.set_xlabel("Rounds elapsed (thousands)")
    folder = RESULTS / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "switch.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(folder / "switch.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    data = pd.read_csv(RESULTS / "switch_runs.csv")
    trace = pd.read_csv(RESULTS / "switch_trace.csv")
    samples = pd.read_csv(RESULTS / "switch_resamples.csv")
    table = summarize(data, trace, samples)
    table.to_csv(RESULTS / "switch_summary.csv", index=False, float_format="%.10g",
                 lineterminator="\n")
    print(table.round(5).to_string(index=False))
    draw(data, trace)
