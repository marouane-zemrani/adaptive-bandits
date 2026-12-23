"""Check block boundaries, selector memory and the sustained-lead statistic."""

import unittest
from unittest.mock import patch

import numpy as np

from src.benchmark import BLOCK, CONFIGS
from src.bob import BanditOverBandit
from src.selector_study import outcomes
from src.switch_study import (
    BIN, HORIZON, STREAK, lead_delay, probability_trace, resample_delays,
    simulate, switch_outcomes,
)


class SwitchTests(unittest.TestCase):
    def test_fresh_environments_at_both_boundaries(self):
        with patch("src.switch_study.SCHEDULE", ((500, 250), (300, 10), (500, 250))):
            tables = switch_outcomes([42])
        for seed, phase, start, stop in [(42, 250, 0, 5), (1042, 10, 5, 8), (2042, 250, 8, 13)]:
            expected = outcomes([seed], phase, (stop - start) * BLOCK)
            for got, want in zip(tables, expected):
                np.testing.assert_array_equal(got[:, start:stop], want)
        self.assertFalse(np.array_equal(tables[2][:, :5], tables[2][:, 8:]))

    def test_one_exp3_instance_and_pre_decision_probabilities(self):
        # Giving only A rewards makes even a one-block reset observable.
        shape = (1, HORIZON // BLOCK, len(CONFIGS))
        gains = np.zeros(shape, dtype=int)
        gains[:, :, 0] = BLOCK
        losses = np.broadcast_to([1., 2., 3.], shape)
        draws = np.full(shape[:2], 0.1)
        with patch("src.switch_study.switch_outcomes", return_value=(gains, losses, draws)):
            rows, p = simulate([4000])
        agent = BanditOverBandit(3, CONFIGS, BLOCK, HORIZON, seed=1)
        with patch.object(agent, "_rng") as rng:
            rng.choice.return_value = 0
            rng.integers.return_value = 1
            for b in range(HORIZON // BLOCK):
                np.testing.assert_allclose(p[0, b], agent.probabilities())
                arm = agent.select_arm()
                agent.rounds += BLOCK - 1
                agent._successes = BLOCK - 1
                agent.update(arm, 1)
        np.testing.assert_array_equal(rows.end_round, np.arange(BIN, HORIZON + 1, BIN))
        self.assertTrue(rows.bob.eq(BIN // BLOCK).all())
        self.assertTrue(rows.uniform.eq(BIN // BLOCK).all())
        trace = probability_trace(p)
        self.assertEqual(trace.groupby("phase").size().to_dict(), {250: 700, 10: 300})
        self.assertEqual(trace.lead_A.iloc[0], 0)
        self.assertEqual(trace.lead_A.iloc[300], 1)
        self.assertEqual(trace.lead_A.iloc[600], 1)

    def test_ties_break_the_streak_and_censoring_is_distinct_from_zero(self):
        p = np.tile([.5, .25, .25], (2 * STREAK, 1))
        self.assertEqual(lead_delay(p, 0), 0)
        p[STREAK - 1] = [.4, .4, .2]
        self.assertEqual(lead_delay(p, 0), STREAK * BLOCK)
        self.assertIsNone(lead_delay(p[:-1], 0))
        self.assertIsNone(lead_delay(p, 2))

    def test_resampling_keeps_the_order_of_blocks(self):
        p = np.tile([.5, .25, .25], (3, HORIZON // BLOCK, 1))
        p[:, 321:600] = [.25, .25, .5]
        p[:, 600:] = [.25, .5, .25]
        delays = resample_delays(p, repetitions=4)
        self.assertTrue(delays.after_30000.eq(21 * BLOCK).all())
        self.assertTrue(delays.after_60000.isna().all())
