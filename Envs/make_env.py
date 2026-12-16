import gymnasium as gym


def _space_type(space):
    if isinstance(space, gym.spaces.Discrete):
        return "discrete"
    if isinstance(space, gym.spaces.Tuple):
        if all(isinstance(s, gym.spaces.Discrete) for s in space.spaces):
            return "discrete"
        return "continuous"
    return "continuous"  # Box


def _obs_shape(space):
    if isinstance(space, gym.spaces.Discrete):
        return [space.n]  # single-subspace list, so DiscretActorNetwork/ValueNetwork embed it
    if isinstance(space, gym.spaces.Tuple):
        return [s.n for s in space.spaces] # List of number of discrete index for each subspace
    if len(space.shape) > 1:
        return tuple(space.shape)  # image Box, full shape preserved
    return space.shape[0]  # flat-vector Box


def _action_shape(space):
    if isinstance(space, gym.spaces.Discrete):
        return space.n  # number of discrete actions (Categorical output width), not a subspace list
    if isinstance(space, gym.spaces.Tuple):
        return [s.n for s in space.spaces] # List of number of discrete index for each subspace
    return space.shape[0]  # Box


def make_env(env_name, env_kwargs=None):
    env = gym.make(env_name, **(env_kwargs or {}))
    observation_space = env.observation_space
    action_space = env.action_space

    input_type = _space_type(observation_space)
    action_type = _space_type(action_space)
    input_shape = _obs_shape(observation_space)
    action_shape = _action_shape(action_space)

    return env, input_type, action_type, input_shape, action_shape
