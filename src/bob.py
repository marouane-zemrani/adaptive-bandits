"""Bandit-over-Bandit for Bernoulli rewards, adapted from Cheung et al. (2019).

https://proceedings.mlr.press/v89/cheung19b.html, Section 6.3.
Each EXP3 action selects a (window size, exploration weight) pair.
"""

from math import ceil, e, log, sqrt

import numpy as np

from .agents import SlidingWindowUCB


class BanditOverBandit:
    """Run a fresh SW-UCB per block and update EXP3 from observed rewards."""

    def __init__(self, n_arms, configs, block_size, horizon, seed=None):
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive integer.")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be a positive integer.")
        self.configs = tuple(configs)
        if not self.configs:
            raise ValueError("Provide at least one (window, alpha) pair.")
        for window, alpha in self.configs:
            if type(window) is not int or not 1 <= window <= block_size:
                raise ValueError("Each window must fit inside a block.")
            if not np.isfinite(alpha) or alpha < 0:
                raise ValueError("alpha must be finite and non-negative.")

        self.n_arms = n_arms
        self.block_size = block_size
        self.horizon = horizon
        self.rounds = 0
        self.history = []
        self._rng = np.random.default_rng(seed)
        k = len(self.configs)
        blocks = ceil(horizon / block_size)
        self.gamma = min(1.0, sqrt(k * log(k) / ((e - 1) * blocks)))
        self._log_weights = np.zeros(k)
        self._agent = None

    def probabilities(self):
        """EXP3 mixes the learned distribution with uniform exploration."""
        weights = np.exp(self._log_weights - self._log_weights.max())
        return (1 - self.gamma) * weights / weights.sum() + self.gamma / len(weights)

    def select_arm(self):
        if self.rounds >= self.horizon:
            raise RuntimeError("The planned horizon has been reached.")
        if self._agent is None:
            probs = self.probabilities()
            self._choice = self._rng.choice(len(probs), p=probs)
            self._probability = probs[self._choice]
            window, alpha = self.configs[self._choice]
            self._agent = SlidingWindowUCB(
                self.n_arms, window, seed=self._rng.integers(2**32), alpha=alpha
            )
            self._successes = 0
        return self._agent.select_arm()

    def update(self, arm, reward):
        if self._agent is None:
            raise RuntimeError("Call select_arm before update.")
        self._agent.update(arm, reward)
        self.rounds += 1
        self._successes += reward
        if self.rounds % self.block_size and self.rounds < self.horizon:
            return

        # Scale by the full block size so a short final block has less weight.
        gain = self._successes / self.block_size
        estimate = gain / self._probability
        self._log_weights[self._choice] += self.gamma * estimate / len(self.configs)
        self.history.append((self.configs[self._choice], self._successes))
        self._agent = None
