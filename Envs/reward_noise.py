import gymnasium as gym



class NoisyRewardWrapper(gym.RewardWrapper):
    """Add zero-centered Gaussian noise to every step's reward.

    Uses the wrapped env's own np_random (seeded via reset(seed=...)) rather than an
    independent RNG, so a fixed seed reproduces the noise sequence deterministically.
    """

    def __init__(self, env, noise_std: float = 1.0):
        super().__init__(env)
        self.noise_std = noise_std

    def reward(self, reward):
        return reward + float(self.np_random.normal(loc=0.0, scale=self.noise_std))


class NoisyFrozenLakeEnv(NoisyRewardWrapper):
    """FrozenLake-v1 with zero-centered Gaussian noise added to every step's reward.

    metadata is redeclared as a plain dict (shadowing gym.Wrapper's `metadata` property)
    because gym.make()'s registration-time _check_metadata() inspects it at the class level,
    before any instance -- and thus any wrapped env -- exists.
    """

    metadata = {"render_modes": []}

    def __init__(self, noise_std: float = 1.0, inner_max_episode_steps=None, **frozen_lake_kwargs):
        # named `inner_*` rather than `max_episode_steps`: the outer gym.make("NoisyFrozenLake-v1", ...)
        # call intercepts that exact name for its own TimeLimit wrapper and never forwards it into
        # this __init__'s kwargs, so a differently-named kwarg is needed to reach the inner FrozenLake-v1.
        env = gym.make("FrozenLake-v1", max_episode_steps=inner_max_episode_steps, **frozen_lake_kwargs)
        super().__init__(env, noise_std=noise_std)


class NoisyCartPoleEnv(NoisyRewardWrapper):
    """CartPole-v1 with zero-centered Gaussian noise added to every step's reward.

    metadata is redeclared as a plain dict (shadowing gym.Wrapper's `metadata` property)
    because gym.make()'s registration-time _check_metadata() inspects it at the class level,
    before any instance -- and thus any wrapped env -- exists.
    """

    metadata = {"render_modes": []}

    def __init__(self, noise_std: float = 2.0, **cartpole_kwargs):
        env = gym.make("CartPole-v1", **cartpole_kwargs)
        super().__init__(env, noise_std=noise_std)
