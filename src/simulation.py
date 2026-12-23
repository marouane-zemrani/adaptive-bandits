import numpy as np

from .metrics import instantaneous_regret


def simulate(env, agent, horizon: int):
    """Run one trajectory, advancing both the environment and the agent."""
    if env.n_arms != agent.n_arms:
        raise ValueError("Agent and environment must have the same number of arms.")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer.")

    actions = np.empty(horizon, dtype=int)
    rewards = np.empty(horizon, dtype=int)
    regrets = np.empty(horizon)

    for t in range(horizon):
        arm = agent.select_arm()
        # A pull can switch the environment to the next phase.
        regrets[t] = instantaneous_regret(env.current_means(), arm)
        reward = env.pull(arm)
        agent.update(arm, reward)
        actions[t] = arm
        rewards[t] = reward

    return {
        "actions": actions,
        "rewards": rewards,
        "regrets": regrets,
        "cumulative_regret": np.cumsum(regrets),
    }
