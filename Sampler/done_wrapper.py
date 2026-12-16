import gymnasium as gym


class DoneWrapper(gym.Wrapper):
    """Freeze at the last real observation once terminal, forever, until reset() is called.

    Reports terminated=False, truncated=False at the Gymnasium API level on every step
    (real or frozen) so gymnasium.vector.SyncVectorEnv's autoreset_mode=DISABLED bookkeeping
    never blocks re-stepping this sub-env. The real termination signal is smuggled through
    info["real_done"] instead, which SyncVectorEnv batches into a (B,) array automatically.
    """

    def __init__(self, env):
        super().__init__(env)
        self.terminal = False
        self._last_obs = None

    def reset(self, **kwargs):
        self.terminal = False
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        if self.terminal:
            return self._last_obs, 0.0, False, False, {"real_done": True}

        obs, reward, terminated, truncated, info = self.env.step(action)
        real_done = terminated or truncated
        if real_done:
            self.terminal = True
            self._last_obs = obs
        info["real_done"] = real_done
        return obs, reward, False, False, info
