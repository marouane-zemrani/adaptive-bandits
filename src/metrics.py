def instantaneous_regret(means, arm: int) -> float:
    """Expected reward lost relative to the best arm in this round."""
    if not 0 <= arm < len(means):
        raise IndexError("Arm index out of range.")
    return float(max(means) - means[arm])
