import numpy as np


class StationaryBernoulliBandit:
    """Each arm has a fixed probability of returning a reward of 1."""

    def __init__(self, probabilities, seed=None):
        p = np.array(probabilities, dtype=float)
        if p.ndim != 1 or p.size == 0:
            raise ValueError("Provide a non-empty list of arm probabilities.")
        if not np.all((0 <= p) & (p <= 1)):
            raise ValueError("Each probability must be between 0 and 1.")

        self._probabilities = p
        self.n_arms = len(p)
        self._rng = np.random.default_rng(seed)

    def pull(self, arm: int) -> int:
        """Play one arm and return only the observed reward."""
        if not 0 <= arm < self.n_arms:
            raise IndexError("Arm index out of range.")

        probability = self._probabilities[arm]
        draw = self._rng.random()
        return int(draw < probability)
