"""Matched BOB versus uniform selection with the same lower-level restarts.

Run from the repository root with python -m src.selector_study. Block outcomes
can be computed in batches because the environment is exogenous and SW-UCB has
no memory across blocks. Only the selected gain enters the EXP3 update.
"""

import csv
from math import ceil

import numpy as np

from .benchmark import BLOCK, CONFIGS, PHASES, RESULTS
from .bob import BanditOverBandit


HORIZONS = (10_000, 100_000)
RUNS = range(3000, 3300)
N_ARMS = 3
BATCH_SIZE = 10


def draws(seed, phase, horizon):
    """Use independent streams for phases, rewards, arm ties and block choices."""
    streams = np.random.SeedSequence([seed, phase]).spawn(4)
    env, reward, ties, selector = map(np.random.default_rng, streams)
    means = env.random((ceil(horizon / phase), N_ARMS))
    return (means, reward.random(horizon), ties.random(horizon),
            selector.random(horizon // BLOCK))


def block_outcomes(means, reward, ties, phase, config, *, phase_offsets=None,
                   return_round_regrets=False):
    """Simulate one SW-UCB configuration for every seed and block in parallel."""
    window, alpha = config
    runs, horizon = reward.shape
    if horizon % BLOCK or window > BLOCK:
        raise ValueError("The study uses whole blocks and windows no larger than a block.")
    n = runs * (horizon // BLOCK)
    row = np.arange(n)
    offset = np.repeat(np.arange(runs) * means.shape[1], horizon // BLOCK)
    start = np.tile(np.arange(0, horizon, BLOCK), runs)
    if phase_offsets is not None:
        # A random initial age prevents systematic synchrony with the block clock.
        ages = np.asarray(phase_offsets)
        if (ages.shape != (runs,) or ages.dtype.kind not in "iu"
                or (ages < 0).any() or (ages >= phase).any()
                or means.shape[1] * phase < horizon + int(ages.max())):
            raise ValueError("Invalid initial ages or insufficient phase means.")
        start += np.repeat(ages.astype(int), horizon // BLOCK)
    means = means.reshape(-1, N_ARMS)
    reward = np.ascontiguousarray(reward.reshape(n, BLOCK).T)
    ties = np.ascontiguousarray(ties.reshape(n, BLOCK).T)
    counts = np.zeros((N_ARMS, n), dtype=int)
    sums = np.zeros_like(counts)
    past_arm = np.empty((window, n), dtype=np.int8)
    past_gain = np.empty((window, n), dtype=bool)
    successes = np.zeros(n, dtype=int)
    regret = np.zeros(n)
    if return_round_regrets:
        round_regrets = np.empty((n, BLOCK))

    for t in range(BLOCK):
        # Missing arms have priority. Resolve ties using one shared uniform
        # per round, so identical action histories can be compared exactly.
        safe = np.maximum(counts, 1)
        score = sums / safe + alpha * np.sqrt(2 * np.log(max(1, min(t, window))) / safe)
        score[counts == 0] = np.inf
        best = score == score.max(axis=0)
        rank = (ties[t] * best.sum(axis=0)).astype(int)
        arm = np.argmax(best.cumsum(axis=0) > rank, axis=0)

        current = means[offset + (start + t) // phase]
        chosen = current[row, arm]
        gain = reward[t] < chosen
        gap = current.max(axis=1) - chosen
        regret += gap
        if return_round_regrets:
            round_regrets[:, t] = gap
        successes += gain

        slot = t % window
        if t >= window:
            old = past_arm[slot]
            counts[old, row] -= 1
            sums[old, row] -= past_gain[slot]
        past_arm[slot], past_gain[slot] = arm, gain
        counts[arm, row] += 1
        sums[arm, row] += gain
    tables = successes.reshape(runs, -1), regret.reshape(runs, -1)
    if return_round_regrets:
        return *tables, round_regrets.reshape(runs, horizon)
    return tables


def outcomes(seeds, phase, horizon):
    samples = [draws(s, phase, horizon) for s in seeds]
    means, reward, ties, choices = map(np.stack, zip(*samples))
    tables = [block_outcomes(means, reward, ties, phase, c) for c in CONFIGS]
    gains, regrets = (np.stack(arrays, axis=-1) for arrays in zip(*tables))
    return gains, regrets, choices


def compare(gains, choices, horizon, *, return_probabilities=False):
    """Run EXP3 once per horizon, optionally recording its pre-decision probabilities."""
    blocks = horizon // BLOCK
    k = len(CONFIGS)
    gamma = BanditOverBandit(N_ARMS, CONFIGS, BLOCK, horizon, seed=0).gamma
    runs = np.arange(len(choices))
    log_weights = np.zeros((len(runs), k))
    bob = np.empty((len(runs), blocks), dtype=int)
    if return_probabilities:
        probabilities = np.empty((len(runs), blocks, k))
    uniform = (k * choices[:, :blocks]).astype(int)
    for b in range(blocks):
        weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
        p = (1 - gamma) * weights / weights.sum(axis=1, keepdims=True) + gamma / k
        if return_probabilities:
            probabilities[:, b] = p
        cdf = p.cumsum(axis=1)
        cdf /= cdf[:, -1:]
        j = (choices[:, b, None] >= cdf).sum(axis=1)
        bob[:, b] = j
        observed = gains[runs, b, j] / BLOCK
        log_weights[runs, j] += gamma * (observed / p[runs, j]) / k
    # Evaluation occurs after all choices. Unchosen outcomes cannot affect learning.
    if return_probabilities:
        return bob, uniform, probabilities
    return bob, uniform


def run_study():
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "selector_runs.csv"
    fields = ["phase", "horizon", "seed", "bob", "uniform", "same_blocks",
              "bob_A", "bob_B", "bob_C", "reset_A", "reset_B", "reset_C"]
    with path.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        for phase in PHASES:
            for start in range(0, len(RUNS), BATCH_SIZE):
                seeds = RUNS[start:start + BATCH_SIZE]
                gains, regrets, choices = outcomes(seeds, phase, max(HORIZONS))
                for horizon in HORIZONS:
                    blocks = horizon // BLOCK
                    bob, uniform = compare(gains, choices, horizon)
                    for i, seed in enumerate(seeds):
                        loss = regrets[i, :blocks]
                        times = np.arange(blocks)
                        writer.writerow([
                            phase, horizon, seed, loss[times, bob[i]].sum(),
                            loss[times, uniform[i]].sum(), (bob[i] == uniform[i]).sum(),
                            *np.bincount(bob[i], minlength=3), *loss.sum(axis=0),
                        ])
                if (start + len(seeds)) % 50 == 0:
                    print(f"Phase {phase}, {start + len(seeds)} pairs per horizon", flush=True)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    run_study()
