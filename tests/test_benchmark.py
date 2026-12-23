"""Small deterministic checks for the experiment. No benchmark run required."""

import unittest

import numpy as np

from src.benchmark import CONFIGS, policies
from src.bob import BanditOverBandit
from src.environments import RandomPhaseBandit, SwitchingBernoulliBandit
from src.simulation import simulate


class BenchmarkTests(unittest.TestCase):
    def test_paired_phases_ignore_actions(self):
        left = RandomPhaseBandit(3, 30, seed=200)
        right = RandomPhaseBandit(3, 30, seed=200)
        for _ in range(4):
            means = left.current_means()
            for _ in range(30):
                np.testing.assert_array_equal(means, left.current_means())
                np.testing.assert_array_equal(means, right.current_means())
                left.pull(0)
                right.pull(2)
            self.assertFalse(np.array_equal(means, left.current_means()))

    def test_regret_uses_pre_switch_means(self):
        class AlwaysFirst:
            n_arms = 2

            def select_arm(self):
                return 0

            def update(self, arm, reward):
                pass

        env = SwitchingBernoulliBandit([1, 0], [0, 1], 2, repeat=True)
        run = simulate(env, AlwaysFirst(), 5)
        np.testing.assert_array_equal(run["cumulative_regret"], [0, 0, 1, 2, 2])

    def test_exp3_update_and_uniform_control(self):
        agents = dict(policies(1200))
        bob, uniform = agents["BOB"], agents["Uniform"]
        for i in range(100):
            for agent in (bob, uniform):
                agent.update(agent.select_arm(), 1)
                if i < 99:
                    self.assertFalse(agent.history)
        self.assertEqual(bob.history, uniform.history)
        pair, successes = bob.history[0]
        self.assertEqual(successes, 100)
        self.assertGreater(bob.probabilities()[CONFIGS.index(pair)], 1 / 3)
        np.testing.assert_allclose(uniform.probabilities(), np.full(3, 1 / 3))

    def test_restart_and_short_final_block(self):
        agent = BanditOverBandit(3, CONFIGS, 100, 103, seed=1)
        actions = []
        for _ in range(103):
            arm = agent.select_arm()
            actions.append(arm)
            agent.update(arm, 1)
        self.assertEqual([x[1] for x in agent.history], [100, 3])
        self.assertEqual(set(actions[-3:]), {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
