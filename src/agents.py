from collections import deque

import numpy as np


class SlidingWindowUCB:
    """UCB using the last window_size rounds across all arms."""

    def __init__(self, n_arms: int, window_size: int, seed=None, *, alpha=1.0):
        if type(n_arms) is not int or n_arms < 1:
            raise ValueError("n_arms must be a positive integer.")
        if type(window_size) is not int or window_size < 1:
            raise ValueError("window_size must be a positive integer.")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative.")

        self.n_arms = n_arms
        self.alpha = alpha
        self._history = deque(maxlen=window_size)
        self._rng = np.random.default_rng(seed)

    def select_arm(self) -> int:
        """Prioritize missing arms, then maximize mean reward plus exploration."""
        counts = np.zeros(self.n_arms, dtype=int)
        totals = np.zeros(self.n_arms)
        for arm, reward in self._history:
            counts[arm] += 1
            totals[arm] += reward

        missing = np.flatnonzero(counts == 0)
        if missing.size:
            return int(self._rng.choice(missing))

        means = totals / counts
        bonus = np.sqrt(2 * np.log(len(self._history)) / counts)
        scores = means + self.alpha * bonus
        best = np.flatnonzero(scores == scores.max())
        return int(self._rng.choice(best))

    def update(self, arm: int, reward: int) -> None:
        """Append one observation, dropping the oldest when the window is full."""
        if not 0 <= arm < self.n_arms:
            raise IndexError("Arm index out of range.")
        if reward not in (0, 1):
            raise ValueError("Expected a Bernoulli reward of 0 or 1.")
        self._history.append((arm, reward))
