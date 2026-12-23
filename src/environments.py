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

    def current_means(self):
        """Expected rewards for the next pull, for evaluation only."""
        return self._probabilities.copy()

    def pull(self, arm: int) -> int:
        """Play one arm and return only the observed reward."""
        if not 0 <= arm < self.n_arms:
            raise IndexError("Arm index out of range.")

        probability = self._probabilities[arm]
        draw = self._rng.random()
        return int(draw < probability)


class SwitchingBernoulliBandit(StationaryBernoulliBandit):
    """Switch once, or alternate every change_after pulls with repeat=True."""

    def __init__(self, before, after, change_after: int, seed=None, *, repeat=False):
        super().__init__(before, seed=seed)
        if type(change_after) is not int or change_after < 1:
            raise ValueError("change_after must be a positive integer.")

        self._after = np.array(after, dtype=float)
        if self._after.shape != self._probabilities.shape:
            raise ValueError("Both phases must have the same number of arms.")
        if not np.all((0 <= self._after) & (self._after <= 1)):
            raise ValueError("Each probability must be between 0 and 1.")

        self._change_after = change_after
        self._repeat = repeat
        self._pulls = 0

    def pull(self, arm: int) -> int:
        reward = super().pull(arm)
        self._pulls += 1
        if self._pulls == self._change_after:
            self._probabilities, self._after = self._after, self._probabilities
            if self._repeat:
                self._pulls = 0
        return reward


class RandomPhaseBandit(StationaryBernoulliBandit):
    """Draw independent uniform arm probabilities at the start of each phase."""

    def __init__(self, n_arms: int, phase_length: int, seed=None):
        if type(n_arms) is not int or n_arms < 1:
            raise ValueError("n_arms must be a positive integer.")
        if type(phase_length) is not int or phase_length < 1:
            raise ValueError("phase_length must be a positive integer.")

        # Separate the random phase schedule from the reward draws.
        phase_seed, reward_seed = np.random.SeedSequence(seed).spawn(2)
        self._phase_rng = np.random.default_rng(phase_seed)
        super().__init__(self._phase_rng.random(n_arms), seed=reward_seed)
        self._phase_length = phase_length
        self._pulls = 0

    def pull(self, arm: int) -> int:
        reward = super().pull(arm)
        self._pulls += 1
        if self._pulls == self._phase_length:
            self._probabilities = self._phase_rng.random(self.n_arms)
            self._pulls = 0
        return reward
