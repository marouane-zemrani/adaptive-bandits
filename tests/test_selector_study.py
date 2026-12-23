"""Replay the batched experiment with the original, one-round-at-a-time agents."""

import unittest

import numpy as np

from src.agents import SlidingWindowUCB
from src.benchmark import BLOCK, CONFIGS
from src.bob import BanditOverBandit
from src.selector_study import compare, draws, outcomes


class SharedDraws:
    """Drive the scalar agents with the same uniforms as the batched code."""

    def __init__(self, values):
        self.values = iter(values)

    def choice(self, options, p=None):
        u = next(self.values)
        if p is None:
            return options[int(u * len(options))]
        return np.searchsorted(np.cumsum(p) / sum(p), u, side="right")

    def integers(self, upper):
        return 1  # The inner seed is irrelevant when replaying block rewards.


class SelectorTests(unittest.TestCase):
    def test_each_configuration_matches_scalar_agent(self):
        seeds = (5, 16)
        horizon = 3 * BLOCK
        for phase in (10, 30, 250):
            gains, regrets, choices = outcomes(seeds, phase, horizon)
            for i, seed in enumerate(seeds):
                means, reward, ties, u = draws(seed, phase, horizon)
                np.testing.assert_array_equal(choices[i], u)
                for j, (w, alpha) in enumerate(CONFIGS):
                    for b in range(horizon // BLOCK):
                        agent = SlidingWindowUCB(3, w, alpha=alpha)
                        agent._rng = SharedDraws(ties[b * BLOCK:])
                        successes, regret = 0, 0.0
                        for t in range(b * BLOCK, (b + 1) * BLOCK):
                            arm = agent.select_arm()
                            p = means[t // phase]
                            gain = int(reward[t] < p[arm])
                            agent.update(arm, gain)
                            successes += gain
                            regret += p.max() - p[arm]
                        self.assertEqual(gains[i, b, j], successes)
                        self.assertAlmostEqual(regrets[i, b, j], regret)

    def test_both_selectors_match_scalar_decisions(self):
        rng = np.random.default_rng(77)
        choices = rng.random((2, 1000))
        gains = rng.integers(0, 101, (2, 1000, len(CONFIGS)))
        for horizon in (10_000, 100_000):
            bob, uniform = compare(gains, choices, horizon)
            np.testing.assert_array_equal(uniform, (choices[:, :horizon // BLOCK] * 3).astype(int))
            for i in range(2):
                agent = BanditOverBandit(3, CONFIGS, BLOCK, horizon, seed=0)
                agent._rng = SharedDraws(choices[i])
                for b, j in enumerate(bob[i]):
                    arm = agent.select_arm()
                    self.assertEqual(agent._choice, j)
                    # Replay the observed block sum at the last round.
                    agent.rounds += BLOCK - 1
                    agent._successes = int(gains[i, b, j])
                    agent.update(arm, 0)

    def test_unchosen_gains_do_not_affect_future_choices(self):
        rng = np.random.default_rng(23)
        draws_ = rng.random((4, 100))
        gains = rng.integers(0, 101, (4, 100, 3))
        choices, _ = compare(gains, draws_, 10_000)
        observed_only = np.where(choices[..., None] == np.arange(3), gains, 0)
        replay, _ = compare(observed_only, draws_, 10_000)
        np.testing.assert_array_equal(choices, replay)
