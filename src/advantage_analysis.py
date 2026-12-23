"""One held-out comparison in the specified cyclic environment."""

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from .advantage_study import CASE, CONFIRM, HORIZON, MIN_GAIN
from .benchmark import BLOCK, FIXED, RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def paired_interval(bob, uniform):
    """Percentile interval for one minus the ratio of the two mean regrets."""
    rng = np.random.default_rng(7182)
    samples = []
    for _ in range(50):
        indices = rng.integers(len(bob), size=(1000, len(bob)))
        samples.append(1 - bob[indices].sum(axis=1) / uniform[indices].sum(axis=1))
    return np.quantile(np.concatenate(samples), [.025, .975])


def summarize(frame, trace, profile):
    phase, pattern, high = CASE
    if (sorted(frame.seed) != list(CONFIRM)
            or not frame.pattern.eq(pattern).all() or not frame.phase.eq(phase).all()
            or not frame.high_pct.eq(high).all() or not frame.horizon.eq(HORIZON).all()
            or not frame.offset.between(0, phase - 1).all()):
        raise ValueError("Confirmation requires exactly one pair per held-out seed in the fixed case.")
    if (not np.array_equal(trace.block, np.arange(1, HORIZON // BLOCK + 1))
            or not np.array_equal(profile.round_in_phase, np.arange(1, phase + 1))):
        raise ValueError("Incomplete block or phase records")
    if not np.isfinite(frame.drop(columns="pattern").to_numpy()).all():
        raise ValueError("Invalid trajectory data")
    for table in [trace, profile]:
        values = table[list(FIXED)].to_numpy()
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError("Diagnostic probabilities must be in [0, 1].")
    if (not np.allclose(trace[list(FIXED)].sum(axis=1), 1)
            or not np.allclose(frame[["share_" + j for j in FIXED]].sum(axis=1), 1)):
        raise ValueError("Configuration weights must sum to one.")
    bob = frame.bob.to_numpy()
    uniform = frame.uniform.to_numpy()
    gap = (2 * high - 100) / 100
    if (uniform <= 0).any() or (bob < 0).any() or max(bob.max(), uniform.max()) > HORIZON * gap:
        raise ValueError("Invalid cumulative regret")
    lo, hi = paired_interval(bob, uniform)
    # A single primary test, one observation per pair. The null is a gain <= 5%.
    test = ttest_1samp((1 - MIN_GAIN) * uniform - bob, 0, alternative="greater")
    reduction = 1 - bob.mean() / uniform.mean()
    out = dict(pairs=len(frame), horizon=HORIZON, phase=phase, high_pct=high,
               uniform=uniform.mean(), bob=bob.mean(), regret_saved=(uniform - bob).mean(),
               gain_pct=100 * reduction, ci_low_pct=100 * lo, ci_high_pct=100 * hi,
               threshold_pct=100 * MIN_GAIN, t_stat=test.statistic, p_above_threshold=test.pvalue,
               wins=(bob < uniform).sum(), ties=(bob == uniform).sum(),
               fewer_suboptimal_pulls=(uniform - bob).mean() / gap,
               extra_observed_successes=frame.observed_gain.mean())
    for j in FIXED:
        out["reset_" + j] = frame["reset_" + j].mean()
        out["share_" + j] = frame["share_" + j].mean()
        out["first100_" + j] = trace[j].iloc[:100].mean()
        out["last100_" + j] = trace[j].iloc[-100:].mean()
        if not np.isclose(out["reset_" + j], gap * HORIZON * (1 - profile[j].mean())):
            raise ValueError("Phase accuracy disagrees with fixed-policy regret.")
        if not np.isclose(out["last100_" + j], frame["last_" + j].mean()):
            raise ValueError("Probability trace disagrees with paired trajectories.")
    return pd.DataFrame([out])


def draw(trace, profile):
    """Read left to right, from arm choices to configuration choices."""
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    fig, (arms, settings) = plt.subplots(1, 2, figsize=(7.3, 2.85), sharey=True)
    fig.subplots_adjust(wspace=.15)
    for j, color, marker in zip(FIXED, ["#175b97", "#59766e", "#b44913"], ["o", "s", "^"]):
        arms.plot(profile.round_in_phase, 100 * profile[j], lw=1.4, marker=marker,
                  ms=3.5, color=color, label=f"Setting {j}")
        settings.plot(trace.block, 100 * trace[j], lw=1.5, color=color,
                      marker=marker, markevery=(99, 200), ms=3)
    for ax in (arms, settings):
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
        ax.yaxis.grid(True, color="0.89", lw=.6)
        ax.set_axisbelow(True)
    arms.set_title("Best arm played by each setting", fontsize=10, pad=9)
    arms.set_xticks(profile.round_in_phase)
    arms.set_xlabel("Round within a 10-round phase")
    settings.set_xlim(0, HORIZON // BLOCK)
    settings.axhline(100 / 3, ls=":", lw=1.1, color="0.3", label="Uniform (1/3)")
    settings.set_title("Probability EXP3 selects each setting", fontsize=10, pad=9)
    settings.set_xlabel("Block of 100 rounds")
    fig.legend(ncol=4, loc="upper center", bbox_to_anchor=(.51, 1.16), frameon=False)
    folder = RESULTS / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "advantage.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(folder / "advantage.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    runs = pd.read_csv(RESULTS / "advantage_runs.csv")
    trace = pd.read_csv(RESULTS / "advantage_trace.csv")
    profile = pd.read_csv(RESULTS / "advantage_profile.csv")
    table = summarize(runs, trace, profile)
    table.to_csv(RESULTS / "advantage_summary.csv", index=False, float_format="%.12g",
                 lineterminator="\n")
    draw(trace, profile)
    print(table.iloc[0].to_string(float_format=lambda x: f"{x:.8g}"))
