"""Paired trajectories with two unannounced changes in the rate of drift."""

import numpy as np
import pandas as pd

from .benchmark import BLOCK, FIXED, RESULTS
from .selector_study import BATCH_SIZE, compare, outcomes


# (duration, rounds between redraws). Both switches occur at block boundaries.
SCHEDULE = ((30_000, 250), (30_000, 10), (40_000, 250))
HORIZON = sum(length for length, _ in SCHEDULE)
SEEDS = range(4000, 4300)
BIN = 5_000
# Independent constant-rate data identified these targets before the switch study.
TARGET = {250: "A", 10: "C"}
STREAK = 10
BOUNDARIES = np.cumsum([0] + [n for n, _ in SCHEDULE]).tolist()
SEGMENTS = list(zip(BOUNDARIES, BOUNDARIES[1:]))


def switch_outcomes(seeds):
    """Generate fresh draws for each segment, including the return to L=250."""
    segments = [
        outcomes([s + 1000 * i for s in seeds], phase, length)
        for i, (length, phase) in enumerate(SCHEDULE)
    ]
    return tuple(np.concatenate(arrays, axis=1) for arrays in zip(*segments))


def simulate(seeds):
    gains, loss, draws = switch_outcomes(seeds)
    # One call across all 1,000 blocks. No regime or change time enters EXP3.
    bob, uniform, p = compare(gains, draws, HORIZON, return_probabilities=True)
    rows = np.arange(len(seeds))[:, None]
    blocks = np.arange(HORIZON // BLOCK)

    def totals(values):
        return values.reshape(len(seeds), HORIZON // BIN, BIN // BLOCK).sum(axis=2).ravel()

    # Each row covers a disjoint 5,000-round interval of one trajectory pair.
    data = dict(seed=np.repeat(seeds, HORIZON // BIN),
                end_round=np.tile(np.arange(BIN, HORIZON + 1, BIN), len(seeds)),
                bob=totals(loss[rows, blocks, bob]),
                uniform=totals(loss[rows, blocks, uniform]))
    for j, label in enumerate(FIXED):
        data['reset_' + label] = totals(loss[:, :, j])
        data['bob_' + label] = totals(bob == j)
    return pd.DataFrame(data), p


def probability_trace(p):
    """Average pre-decision probabilities and individual strict leads by block."""
    lead = p == p.max(axis=2, keepdims=True)
    lead &= lead.sum(axis=2, keepdims=True) == 1
    trace = dict(start_round=np.arange(1, HORIZON + 1, BLOCK),
                 phase=np.concatenate([np.full(n // BLOCK, phase) for n, phase in SCHEDULE]))
    for j, label in enumerate(FIXED):
        trace['p_' + label] = p[:, :, j].mean(axis=0)
        trace['lead_' + label] = lead[:, :, j].mean(axis=0)
    return pd.DataFrame(trace)


def lead_delay(probabilities, target):
    """Elapsed rounds at the start of a ten-block strict lead, or None if censored."""
    if len(probabilities) < STREAK:
        return None
    rivals = np.delete(probabilities, target, axis=1)
    ahead = probabilities[:, target] > rivals.max(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(ahead, STREAK)
    starts = np.flatnonzero(windows.all(axis=1))
    return int(starts[0]) * BLOCK if len(starts) else None


def resample_delays(p, repetitions=2000):
    """Resample whole paths. Each resample uses the same weights on both sides of a switch."""
    n = len(p)
    rng = np.random.default_rng(983)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=repetitions) / n
    data = {"replicate": np.arange(1, repetitions + 1)}
    for (start, end), (_, phase) in zip(SEGMENTS[1:], SCHEDULE[1:]):
        target = FIXED.index(TARGET[phase])
        values = p[:, start // BLOCK:end // BLOCK].reshape(n, -1)
        curves = (weights @ values).reshape(repetitions, -1, len(FIXED))
        delays = [lead_delay(curve, target) for curve in curves]
        data[f"after_{start}"] = pd.array(delays, dtype="Int64")
    return pd.DataFrame(data)


def run_study():
    frames, probabilities = [], []
    for i in range(0, len(SEEDS), BATCH_SIZE):
        batch, p = simulate(SEEDS[i:i + BATCH_SIZE])
        frames.append(batch)
        probabilities.append(p)
        if len(probabilities) % 5 == 0:
            print(f"Simulated {sum(len(x) for x in probabilities)} pairs", flush=True)
    RESULTS.mkdir(exist_ok=True)
    runs = pd.concat(frames, ignore_index=True)
    p = np.concatenate(probabilities)
    trace = probability_trace(p)
    resample_delays(p).to_csv(RESULTS / "switch_resamples.csv", index=False, lineterminator="\n")
    runs.to_csv(RESULTS / "switch_runs.csv", index=False, lineterminator="\n")
    trace.to_csv(RESULTS / "switch_trace.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    run_study()
