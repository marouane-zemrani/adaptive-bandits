"""Reproduce the exploratory cases and independently test the chosen 10-round cycle."""

import argparse
from math import ceil

import numpy as np
import pandas as pd

from .benchmark import BLOCK, CONFIGS, FIXED, RESULTS
from .selector_study import BATCH_SIZE, N_ARMS, block_outcomes, compare


HORIZON = 100_000
LENGTHS = (5, 10, 15, 20, 30, 50, 100, 250, 1000)
# Only these two profiles were inspected before fixing the confirmation case.
PROFILES = (("redraw", 0), ("cycle", 90))
CASE = (10, "cycle", 90)
SCREEN = range(7000, 7010)
CONFIRM = range(8000, 8300)
MIN_GAIN = 0.05


def environment(seed, phase, pattern, high, horizon):
    """Three Bernoulli arms. The schedule is fixed within a run and hidden from EXP3."""
    streams = np.random.SeedSequence([seed, phase, 71]).spawn(5)
    age, env, reward, ties, selector = map(np.random.default_rng, streams)
    offset = int(age.integers(phase))
    count = ceil((horizon + phase - 1) / phase)
    if pattern == "redraw":
        means = env.random((count, N_ARMS))
    elif pattern == "cycle":
        order = env.permutation(N_ARMS)
        leaders = order[np.arange(count) % N_ARMS]
        means = np.full((count, N_ARMS), (100 - high) / 100)
        means[np.arange(count), leaders] = high / 100
    else:
        raise ValueError(f"Unknown pattern: {pattern}")
    return (means, offset, reward.random(horizon), ties.random(horizon),
            selector.random(horizon // BLOCK))


def simulate(seeds, phase, pattern, high, horizon=HORIZON, *, diagnostics=False):
    values = [environment(s, phase, pattern, high, horizon) for s in seeds]
    means, ages, reward, ties, choices = map(np.stack, zip(*values))
    tables = [block_outcomes(means, reward, ties, phase, c, phase_offsets=ages,
                             return_round_regrets=diagnostics) for c in CONFIGS]
    gains, regrets = (np.stack([table[k] for table in tables], axis=-1) for k in (0, 1))
    bob, uniform, probs = compare(gains, choices, horizon, return_probabilities=True)
    i = np.arange(len(seeds))[:, None]
    b = np.arange(horizon // BLOCK)
    data = dict(seed=list(seeds), pattern=pattern, high_pct=high, phase=phase,
                horizon=horizon, offset=ages,
                bob=regrets[i, b, bob].sum(axis=1),
                uniform=regrets[i, b, uniform].sum(axis=1),
                observed_gain=(gains[i, b, bob] - gains[i, b, uniform]).sum(axis=1))
    for j, label in enumerate(FIXED):
        data["reset_" + label] = regrets[:, :, j].sum(axis=1)
        data["share_" + label] = (bob == j).mean(axis=1)
        data["last_" + label] = probs[:, -100:, j].mean(axis=1)
    if not diagnostics:
        return pd.DataFrame(data)
    # Evaluation only. Group by position in the true phase, allowing an initial offset.
    if (phase, pattern, high) != CASE or horizon % phase:
        raise ValueError("Diagnostics require the fixed cycle and whole periods of 10 rounds.")
    positions = (np.arange(phase)[None, :] - ages[:, None]) % phase
    accuracy = {}
    for label, (_, _, gaps) in zip(FIXED, tables):
        by_position = (gaps == 0).reshape(len(seeds), -1, phase).mean(axis=1)
        accuracy[label] = by_position[i, positions]
    return pd.DataFrame(data), probs, np.stack(list(accuracy.values()), axis=-1)


def screen():
    rows = []
    for pattern, high in PROFILES:
        for phase in LENGTHS:
            frame = simulate(SCREEN, phase, pattern, high)
            gain = 100 * (1 - frame.bob.mean() / frame.uniform.mean())
            row = dict(pattern=pattern, high_pct=high, phase=phase, pairs=len(frame),
                       horizon=HORIZON, gain_pct=gain)
            for k in ("bob", "uniform", "reset_A", "reset_B", "reset_C"):
                row[k] = frame[k].mean()
            rows.append(row)
        print(pattern, high, "relative reductions (%)",
              [round(float(row["gain_pct"]), 2) for row in rows[-len(LENGTHS):]], flush=True)
    return pd.DataFrame(rows)


def crossed_settings():
    """Post hoc comparison of window and bonus. Neither crossed pair is offered to EXP3."""
    frames = []
    for start in range(0, len(CONFIRM), BATCH_SIZE):
        seeds = CONFIRM[start:start + BATCH_SIZE]
        values = [environment(s, *CASE, HORIZON) for s in seeds]
        means, ages, rewards, ties, _ = map(np.stack, zip(*values))
        data = {"seed": list(seeds)}
        for config, name in [((20, 1.0), "w20_alpha1"), ((100, 0.2), "w100_alpha02")]:
            _, regret = block_outcomes(means, rewards, ties, CASE[0], config, phase_offsets=ages)
            data[name] = regret.sum(axis=1)
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


def confirm():
    rows, probabilities, accuracies = [], [], []
    for start in range(0, len(CONFIRM), BATCH_SIZE):
        batch = CONFIRM[start:start + BATCH_SIZE]
        frame, p, accuracy = simulate(batch, *CASE, diagnostics=True)
        rows.append(frame)
        probabilities.append(p)
        accuracies.append(accuracy)
        if (start + len(batch)) % 50 == 0:
            print(f"Confirmed {start + len(batch)} pairs", flush=True)
    trace = pd.DataFrame(np.concatenate(probabilities).mean(axis=0), columns=FIXED)
    trace.insert(0, "block", np.arange(1, len(trace) + 1))
    profile = pd.DataFrame(np.concatenate(accuracies).mean(axis=0), columns=FIXED)
    profile.insert(0, "round_in_phase", np.arange(1, CASE[0] + 1))
    return pd.concat(rows, ignore_index=True), trace, profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["screen", "confirm", "ablation"])
    stage = parser.parse_args().stage
    RESULTS.mkdir(exist_ok=True)
    if stage == "screen":
        grid = screen()
        grid.to_csv(RESULTS / "advantage_screen.csv", index=False, lineterminator="\n")
    elif stage == "ablation":
        crossed = crossed_settings()
        crossed.to_csv(RESULTS / "advantage_ablation.csv", index=False, lineterminator="\n")
        print(crossed.drop(columns="seed").mean())
    else:
        print("Independent confirmation", CASE, flush=True)
        for name, data in zip(("runs", "trace", "profile"), confirm()):
            data.to_csv(RESULTS / f"advantage_{name}.csv", index=False, lineterminator="\n")
