import torch
import torch.nn as nn
import torch.nn.functional as F

from .tuple_discrete_encoder import TupleDiscreteEncoder
from .obs_normalizer import ObsNormalizer


class FValueNetwork(nn.Module):
    """
    F-value network for discrete and continuous action/state spaces.
    The Future-informed value of F value is defined as the expected value of the
    future return given the current state and action and a feature z of the future trajectory.
    In the implementation below, we assume that the feature z is a concatenation of
    the k_reward future rewards, the k_state future states, k_action future actions --
    independently sized per component, since e.g. looking further ahead in reward than in
    state/action is useful even when their windows aren't the same length -- and a single
    shared slot-validity block (k_max wide, k_max = max(k_state, k_action, k_reward)) that
    flags which future slots fall past the rollout's end or a done boundary.
    The network takes as input the current state, current action, and the feature z,
    and outputs the F-value.
    """
    def __init__(self, state_size, action_size, k_state, k_action, k_reward, hidden_dim=128,
                 embedding_dim=128, normalize_obs=False, **kwargs):
        super().__init__()
        # If state_size is a list, we assume it's a tuple of discrete components and use a
        if type(state_size) is list:
            self.state_encoder = TupleDiscreteEncoder(state_size, embedding_dim)
            state_width = self.state_encoder.output_size
            self.obs_normalizer = None
            self.state_mlp_encoder = None
        # If state_size is an int, we assume it's a continuous state space and use an MLP
        else:
            self.state_encoder = None
            self.obs_normalizer = ObsNormalizer(state_size) if normalize_obs else None
            # If embedding_dim is given, use an MLP to encode the continuous state space
            if embedding_dim is not None:
                self.state_mlp_encoder = nn.Sequential(nn.Linear(state_size, embedding_dim), nn.Tanh())
                state_width = embedding_dim
            else:
                self.state_mlp_encoder = None
                state_width = state_size

        # If action_size is a list, we assume it's a tuple of discrete components and use a
        if type(action_size) is list:
            self.action_encoder = TupleDiscreteEncoder(action_size, embedding_dim)
            action_width = self.action_encoder.output_size
            self.action_mlp_encoder = None
        # If action_size is an int, we assume it's a continuous action space and use an MLP
        else:
            self.action_encoder = None
            # If embedding_dim is given, use an MLP to encode the continuous action space
            if embedding_dim is not None:
                self.action_mlp_encoder = nn.Sequential(nn.Linear(action_size, embedding_dim), nn.Tanh())
                action_width = embedding_dim
            else:
                self.action_mlp_encoder = None
                action_width = action_size

        self.k_state = k_state
        self.k_action = k_action
        self.k_reward = k_reward
        self.k_max = max(k_state, k_action, k_reward)

        # future states + future actions + future rewards + one shared valid flag per slot
        z_width = k_state * state_width + k_action * action_width + k_reward + self.k_max
        self.net = nn.Sequential(
            nn.Linear(state_width + action_width + z_width, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def _encode_states(self, states):
        if self.obs_normalizer is not None:
            states = self.obs_normalizer(states, train=False)
        if self.state_encoder is not None:
            return self.state_encoder(states)
        if self.state_mlp_encoder is not None:
            return self.state_mlp_encoder(states)
        return states

    def _encode_actions(self, actions):
        if self.action_encoder is not None:
            return self.action_encoder(actions)
        if self.action_mlp_encoder is not None:
            return self.action_mlp_encoder(actions)
        return actions

    def forward(self, states, actions, window_states, window_actions, window_rewards, slot_valid, **extra):
        # window_* arrive as each component's own k_x+1-slot window (slot 0 = current step,
        # slots 1..k_x = future); slot_valid arrives at the shared k_max+1-slot width (see
        # build_trajectory_window) -- drop slot 0 from each, which leaves window_* at their
        # own k_x length and slot_valid at k_max length.
        window_states = window_states[:, :, 1:]
        window_actions = window_actions[:, :, 1:]
        window_rewards = window_rewards[:, :, 1:]
        slot_valid = slot_valid[:, :, 1:].float()
        B, L = window_rewards.shape[0], window_rewards.shape[1]

        encoded_states = self._encode_states(states)
        encoded_actions = self._encode_actions(actions)

        encoded_window_states = self._encode_states(
            window_states.reshape(B * L * self.k_state, *window_states.shape[3:]))
        encoded_window_states = encoded_window_states.reshape(B, L, -1)
        encoded_window_actions = self._encode_actions(
            window_actions.reshape(B * L * self.k_action, *window_actions.shape[3:]))
        encoded_window_actions = encoded_window_actions.reshape(B, L, -1)

        z = torch.cat([encoded_window_states, encoded_window_actions, window_rewards, slot_valid], dim=-1)

        net_input = torch.cat([encoded_states, encoded_actions, z], dim=-1)
        out = self.net(net_input.reshape(B * L, -1))
        return out.reshape(B, L)
