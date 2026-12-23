"""Checks for the held-out cyclic experiment."""

import unittest
from unittest.mock import patch

import numpy as np

from src.advantage_analysis import paired_interval
from src.advantage_study import CASE, CONFIRM, SCREEN, environment, simulate
from src.agents import SlidingWindowUCB
from src.benchmark import BLOCK, CONFIGS
from src.bob import BanditOverBandit
from tests.test_selector_study import SharedDraws


def replay(seed, horizon):
    """Drive the original scalar agents on the same exogenous draws."""
    means, age, reward, ties, choices = environment(seed, *CASE, horizon)
    values = []
    for uniform in (False, True):
        policy = BanditOverBandit(3, CONFIGS, BLOCK, horizon, seed=0)
        if uniform:
            policy.gamma = 1
        policy._rng = SharedDraws(choices)
        stream = SharedDraws(ties)

        def new_agent(*args, **kwargs):
            instance = SlidingWindowUCB(*args, **kwargs)
            instance._rng = stream
            return instance

        errors = successes = 0
        with patch("src.bob.SlidingWindowUCB", new_agent):
            for t in range(horizon):
                arm = policy.select_arm()
                p = means[(t + age) // CASE[0]]
                gain = int(reward[t] < p[arm])
                policy.update(arm, gain)
                successes += gain
                errors += int(arm != p.argmax())
        values.append((errors * 0.8, successes))
    return values[0][0], values[1][0], values[0][1] - values[1][1]


class CyclicTests(unittest.TestCase):
    def test_cycle_and_separation(self):
        self.assertTrue(set(SCREEN).isdisjoint(CONFIRM))
        means, age, *_ = environment(CONFIRM[0], *CASE, 1000)
        self.assertIn(age, range(10))
        np.testing.assert_array_equal(np.sort(means[:3], axis=1), [[.1, .1, .9]] * 3)
        self.assertEqual(set(means[:3].argmax(axis=1)), {0, 1, 2})
        np.testing.assert_array_equal(means[3:], means[:-3])

    def test_shifted_cycle_matches_scalar_agents(self):
        horizon = 2000
        seeds = [8000, 8001, 8002]
        rows, probabilities, accuracy = simulate(seeds, *CASE, horizon, diagnostics=True)
        self.assertGreater(rows.offset.max(), 0)
        np.testing.assert_allclose(probabilities[:, 0, :], 1 / 3)
        for seed, row in zip(seeds, rows.itertuples()):
            np.testing.assert_allclose([row.bob, row.uniform, row.observed_gain], replay(seed, horizon))
        np.testing.assert_allclose(0.8 * horizon * (1 - accuracy.mean(axis=1)),
                                   rows[["reset_A", "reset_B", "reset_C"]].to_numpy())
        # Diagnostics must leave the selectors' choices and outcomes unchanged.
        self.assertTrue(rows.equals(simulate(seeds, *CASE, horizon)))

    def test_paired_resampling_preserves_constant_ratio(self):
        uniform = np.arange(1., 10.)
        np.testing.assert_allclose(paired_interval(.8 * uniform, uniform), [.2, .2])
