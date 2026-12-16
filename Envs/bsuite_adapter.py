import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dm_env import specs


def _spec_to_box(spec):
    if isinstance(spec, specs.BoundedArray):
        low = np.broadcast_to(spec.minimum, spec.shape).astype(np.float32).reshape(-1)
        high = np.broadcast_to(spec.maximum, spec.shape).astype(np.float32).reshape(-1)
    else:
        low, high = -np.inf, np.inf
    flat_dim = int(np.prod(spec.shape))
    return spaces.Box(low=low, high=high, shape=(flat_dim,), dtype=np.float32)


def _grid_obs_space(spec):
    # +1 per axis reserves an extra sentinel index per axis for the all-zero
    # observation (no cell set) that a one-hot grid env may return at
    # termination -- e.g. DeepSea's _get_observation() once row == size.
    return spaces.Tuple(tuple(spaces.Discrete(n + 1) for n in spec.shape))


def _decode_grid_obs(observation):
    if observation.sum() == 0:
        return tuple(observation.shape)  # sentinel: one past the end of each axis
    return tuple(int(i) for i in np.unravel_index(np.argmax(observation), observation.shape))


class BsuiteToGymnasiumEnv(gym.Env):
    """Adapts a bsuite/dm_env.Environment to the gymnasium.Env API.

    dm_env has no terminated/truncated split -- every LAST timestep sets
    discount=0.0 via dm_env.termination() unless the env explicitly calls
    dm_env.truncation() (discount=1.0 default), so that split is used to
    populate terminated/truncated rather than collapsing both to terminated.

    Observations are flattened (reshape(-1)) uniformly for the continuous
    case, which handles Cartpole/MountainCar's (1, N) leading-dim quirk
    without special-casing per env. grid_obs=True instead treats the
    observation as an N-dimensional one-hot grid (e.g. DeepSea/
    StochasticDeepSea's (size, size) grid marking the agent's (row, column)
    cell) -- a discrete position, not a continuous quantity -- and exposes it
    as Tuple(Discrete, ...) (one axis per observation dimension), decoding
    reset/step observations to the index tuple instead of the raw grid.
    """

    def __init__(self, dm_env_ctor, grid_obs=False, **dm_env_kwargs):
        super().__init__()
        self.dm_env = dm_env_ctor(**dm_env_kwargs)
        self.action_space = spaces.Discrete(self.dm_env.action_spec().num_values)
        self.grid_obs = grid_obs

        if self.grid_obs:
            self.observation_space = _grid_obs_space(self.dm_env.observation_spec())
        else:
            self.observation_space = _spec_to_box(self.dm_env.observation_spec())

    def _decode_obs(self, observation):
        if self.grid_obs:
            return _decode_grid_obs(observation)
        return observation.reshape(-1).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # bsuite envs draw their randomness (Catch's ball column, UmbrellaChain's context,
        # StochasticDeepSea's transitions) from their own RandomState, created at construction
        # with seed=None (OS entropy). Reseed it here so the run seed makes episodes reproducible.
        if seed is not None and hasattr(self.dm_env, "_rng"):
            self.dm_env._rng = np.random.RandomState(seed)
        timestep = self.dm_env.reset()
        return self._decode_obs(timestep.observation), {}

    def step(self, action):
        timestep = self.dm_env.step(action)
        obs = self._decode_obs(timestep.observation)
        reward = float(timestep.reward or 0.0)
        terminated = timestep.last() and timestep.discount == 0.0
        truncated = timestep.last() and timestep.discount != 0.0
        return obs, reward, terminated, truncated, {}
