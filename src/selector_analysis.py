"""Paired inference for the six BOB vs uniform comparisons in the paper."""

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t

from .benchmark import BLOCK, FIXED, PHASES, RESULTS
from .selector_study import HORIZONS, RUNS

matplotlib.use("Agg")
import matplotlib.pyplot as plt


N_TESTS = len(PHASES) * len(HORIZONS)


def bootstrap_interval(differences, phase, horizon):
    """Sensitivity check using 50,000 resamples of whole trajectory pairs."""
    rng = np.random.default_rng([79, phase, horizon])
    n = len(differences)
    means = np.concatenate([
        differences[rng.integers(n, size=(1000, n))].mean(axis=1)
        for _ in range(50)
    ])
    tail = 0.05 / (2 * N_TESTS)
    return np.quantile(means, [tail, 1 - tail])


def paired_summary(frame):
    """One independent observation per trajectory pair. Report per 10,000 pulls."""
    expected = pd.MultiIndex.from_product([PHASES, HORIZONS, RUNS])
    actual = pd.MultiIndex.from_frame(frame[["phase", "horizon", "seed"]])
    if not actual.is_unique or len(actual) != len(expected) or not expected.isin(actual).all():
        raise ValueError("Missing, extra or repeated trajectory pairs")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Nonfinite data")
    rows = []
    for (phase, horizon), group in frame.groupby(["phase", "horizon"]):
        blocks = horizon // BLOCK
        n = len(group)
        if not group[["bob_" + j for j in FIXED]].sum(axis=1).eq(blocks).all():
            raise ValueError("Invalid number of configuration choices")
        scale = 10_000 / horizon
        d = (group.bob - group.uniform) * scale
        se = d.std(ddof=1) / np.sqrt(n)
        radius = t.ppf(1 - 0.05 / (2 * N_TESTS), n - 1) * se
        p = 2 * t.sf(abs(d.mean()) / se, n - 1) if se else float(d.mean() == 0)
        boot_lo, boot_hi = bootstrap_interval(d.to_numpy(), phase, horizon)
        out = dict(phase=phase, horizon=horizon, n=n,
                   bob=group.bob.mean() * scale, uniform=group.uniform.mean() * scale,
                   difference=d.mean(), se=se, lower=d.mean() - radius, upper=d.mean() + radius,
                   adjusted_p=min(1, N_TESTS * p), relative_pct=100 * d.mean() / (group.uniform.mean() * scale),
                   bootstrap_low=boot_lo, bootstrap_high=boot_hi,
                   wins=(d < 0).sum(), agreement=group.same_blocks.mean() / blocks)
        for j in FIXED:
            out["reset_" + j] = group["reset_" + j].mean() * scale
            out["share_" + j] = group["bob_" + j].mean() / blocks
        rows.append(out)
    return pd.DataFrame(rows)


def draw(table):
    """A shared horizontal scale keeps effect sizes comparable across horizons."""
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.2, 2.48))
    ax.axvline(0, lw=0.95, color="0.30", ls="--")
    for y in (0.5, 1.5):
        ax.axhline(y, color="0.88", lw=0.65)
    for horizon, offset, marker, color in zip(HORIZONS, [0.13, -0.13], ["o", "s"],
                                              ["#333333", "#185683"]):
        data = table[table.horizon == horizon].sort_values("phase")
        ax.errorbar(data.difference, np.arange(len(PHASES))[::-1] + offset,
                    xerr=data.upper - data.difference, capsize=3, color=color, lw=1.3,
                    fmt=marker, markersize=5, markerfacecolor="white" if marker == "o" else color,
                    label=f"{horizon:,} rounds")
    ax.set_yticks([2, 1, 0], [f"$L={x}$" for x in PHASES])
    ax.set_ylim(-0.46, 2.46)
    ax.set_xlabel("Difference in pseudo-regret per 10,000 rounds (BOB minus uniform)")
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.97), frameon=False, ncol=2)
    folder = RESULTS / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "selector.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(folder / "selector.png", bbox_inches="tight", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    data = pd.read_csv(RESULTS / "selector_runs.csv")
    table = paired_summary(data)
    table.to_csv(RESULTS / "selector_summary.csv", index=False, float_format="%.10g",
                 lineterminator="\n")
    print(table.round(5).to_string(index=False))
    draw(table)
