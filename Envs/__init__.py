import gymnasium as gym
from bsuite.environments.umbrella_chain import UmbrellaChain

from .make_env import make_env
from .bsuite_adapter import BsuiteToGymnasiumEnv

# FrozenLake-v1 / CartPole-v1 with N(0, noise_std) added to every step's reward
# (env_kwargs noise_std; defaults 1.0 and 2.0).
gym.register(
    id="NoisyFrozenLake-v1",
    entry_point="Envs.reward_noise:NoisyFrozenLakeEnv",
)
gym.register(
    id="NoisyCartPole-v1",
    entry_point="Envs.reward_noise:NoisyCartPoleEnv",
)
# bsuite umbrella chain (Osband et al., 2020); env_kwargs e.g. {"chain_length": 50, "n_distractor": 0}.
gym.register(
    id="bsuite/UmbrellaChain-v0",
    entry_point="Envs.bsuite_adapter:BsuiteToGymnasiumEnv",
    kwargs={"dm_env_ctor": UmbrellaChain},
)

__all__ = ["make_env", "BsuiteToGymnasiumEnv"]
