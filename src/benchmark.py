"""Reproduce the long-horizon BOB comparison with python -m src.benchmark."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .agents import SlidingWindowUCB
from .bob import BanditOverBandit
from .environments import RandomPhaseBandit
from .simulation import simulate


RESULTS = Path(__file__).resolve().parents[1] / "results"
HORIZON = 10_000
BLOCK = 100
PHASES = (10, 30, 250)
SEEDS = range(200, 230)
CONFIGS = ((20, 0.2), (30, 0.5), (100, 1.0))
FIXED = ("A", "B", "C")
POLICIES = ("BOB", *FIXED, "Uniform")


def policies(seed):
    """Construct fresh agents. The two block policies share restart timing."""
    yield "BOB", BanditOverBandit(3, CONFIGS, BLOCK, HORIZON, seed=seed)
    for label, (w, alpha) in zip(FIXED, CONFIGS):
        yield label, SlidingWindowUCB(3, w, seed=seed, alpha=alpha)
    uniform = BanditOverBandit(3, CONFIGS, BLOCK, HORIZON, seed=seed)
    uniform.gamma = 1.0  # EXP3 now samples uniformly regardless of past gains.
    yield "Uniform", uniform


def benchmark(phase):
    """Save one observation per block endpoint and policy, paired by seed."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"phase_{phase}.csv"
    with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "policy", "round", "config", "successes", "regret"])
        for seed in SEEDS:
            for label, agent in policies(1000 + seed):
                env = RandomPhaseBandit(3, phase, seed=seed)
                run = simulate(env, agent, HORIZON)
                totals = run["rewards"].reshape(-1, BLOCK).sum(axis=1)
                endpoints = run["cumulative_regret"][BLOCK - 1::BLOCK]
                for i, (successes, regret) in enumerate(zip(totals, endpoints)):
                    config = label
                    if isinstance(agent, BanditOverBandit):
                        pair, observed = agent.history[i]
                        assert observed == successes
                        config = FIXED[CONFIGS.index(pair)]
                    writer.writerow([seed, label, (i + 1) * BLOCK, config,
                                     successes, f"{regret:.8f}"])
            if (seed + 1) % 5 == 0:
                print(f"Phase {phase}, completed seed {seed}", flush=True)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=PHASES)
    args = parser.parse_args()
    for phase in PHASES if args.phase is None else [args.phase]:
        benchmark(phase)
