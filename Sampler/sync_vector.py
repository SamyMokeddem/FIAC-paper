import numpy as np
import torch
import gymnasium as gym

from .done_wrapper import DoneWrapper


class SyncVector:
    def __init__(self, env_fn, batch_size, action_space, action_size, obs_dim, seeds=None,
                 update_stats=False):
        self.num_envs = batch_size
        self.action_space = action_space
        self.action_size = action_size
        self.obs_dim = obs_dim
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # whether collect() should feed fresh observations into agent.update_obs_stats() -
        # True for the training sampler, False for eval so eval-only data never shifts
        # the normalization statistics the policy is trained under
        self.update_stats = update_stats
        # consumed (set to None) after the first reset() - only that first reset should
        # be seeded, so later episodes advance gymnasium's own np_random naturally
        self.seeds = seeds
        env_fns = [env_fn] * batch_size
        wrapped_fns = [(lambda fn=fn: DoneWrapper(fn())) for fn in env_fns]
        self.episode_metrics = {}
        self._vecenv = gym.vector.SyncVectorEnv(wrapped_fns, autoreset_mode=gym.vector.AutoresetMode.DISABLED)

    def _to_obs_tensor(self, obs_np):
        # a batched Tuple observation space comes back from SyncVectorEnv as a tuple of
        # per-subspace (B,) arrays, not a single (B, num_subspaces) array - stack them into
        # the shape states_roll expects before tensor conversion
        if isinstance(obs_np, tuple):
            obs_np = np.stack(obs_np, axis=-1)
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        # a plain Discrete observation space batches to a (B,) array (one subspace index
        # per env, no feature dim) - add the trailing subspace dim states_roll expects
        if isinstance(self.obs_dim, list) and obs.dim() == 1:
            obs = obs.unsqueeze(-1)
        return obs

    def collect(self, agent, rollout_length):
        B = self.num_envs
        if isinstance(self.obs_dim, tuple):
            obs_shape = self.obs_dim  # image Box, e.g. (10, 10, C) - full shape, not a single width
        elif isinstance(self.obs_dim, list):
            obs_shape = (len(self.obs_dim),)
        else:
            obs_shape = (self.obs_dim,)
        action_shape = () if self.action_space == "discrete" else (self.action_size,)
        action_dtype = torch.long if self.action_space == "discrete" else torch.float32

        states_roll = torch.zeros(B, rollout_length, *obs_shape, device=self.device)
        next_states_roll = torch.zeros(B, rollout_length, *obs_shape, device=self.device)
        actions_roll = torch.zeros(B, rollout_length, *action_shape, dtype=action_dtype, device=self.device)
        next_actions_roll = torch.zeros(B, rollout_length, *action_shape, dtype=action_dtype, device=self.device)
        rewards_roll = torch.zeros(B, rollout_length, device=self.device)
        dones_roll = torch.zeros(B, rollout_length, device=self.device)
        next_dones_roll = torch.zeros(B, rollout_length, device=self.device)

        obs_np, info = self._vecenv.reset(seed=self.seeds)
        self.seeds = None
        obs = self._to_obs_tensor(obs_np)
        if self.update_stats:
            agent.update_obs_stats(obs)
        done_so_far = torch.zeros(B, dtype=torch.bool, device=self.device)
        prev_action = None
        # envs that may report info["true_success"] at their last step (none of the bundled envs do;
        # logged as eval/true_success when present); the vector env fills 0 for envs not reporting it
        true_success = np.zeros(B)
        has_true_success = False

        for t in range(rollout_length):
            dones_roll[:, t] = done_so_far.float()

            with torch.no_grad():
                action, _, _ = agent.actor(obs.unsqueeze(1))
            action = action.squeeze(1)

            if prev_action is not None:
                next_actions_roll[:, t - 1] = prev_action

            next_obs_np, reward_np, terminated_np, truncated_np, info = self._vecenv.step(action.cpu().numpy())
            next_obs = self._to_obs_tensor(next_obs_np)
            if self.update_stats:
                agent.update_obs_stats(next_obs)
            if "true_success" in info:
                true_success += info["true_success"]
                has_true_success = True
            reward = torch.as_tensor(reward_np, dtype=torch.float32, device=self.device)
            real_done = torch.as_tensor(info["real_done"], dtype=torch.bool, device=self.device)

            states_roll[:, t] = obs
            next_states_roll[:, t] = next_obs
            actions_roll[:, t] = action
            rewards_roll[:, t] = reward
            next_dones_roll[:, t] = real_done.float()

            done_so_far = real_done
            obs = next_obs
            prev_action = action

        with torch.no_grad():
            final_action, _, _ = agent.actor(obs.unsqueeze(1))
        next_actions_roll[:, -1] = final_action.squeeze(1)
        # extra per-collect metrics the algos log under eval/; episodes not finished count as failures
        self.episode_metrics = {"true_success": true_success.mean()} if has_true_success else {}

        return (states_roll, actions_roll, rewards_roll, dones_roll,
                next_states_roll, next_actions_roll, next_dones_roll)
