import torch
import torch.nn as nn
import torch.nn.functional as F

from .tuple_discrete_encoder import TupleDiscreteEncoder
from .obs_normalizer import ObsNormalizer


class FValueScalarZNetwork(nn.Module):
    """
    F-value network conditioned on a single scalar feature z per (state, action) pair,
    rather than FValueNetwork's windowed sequence of future states/actions/rewards.
    z is the terminal reward of the current episode (0 if the episode hasn't ended
    within the rollout) -- one scalar per env, broadcast across every timestep of
    that env's rollout by the caller (see Algos/F_TD_AC_Info.py).
    """
    def __init__(self, state_size, action_size, hidden_dim=128, embedding_dim=128,
                 normalize_obs=False, **kwargs):
        super().__init__()
        if type(state_size) is list:
            self.state_encoder = TupleDiscreteEncoder(state_size, embedding_dim)
            state_width = self.state_encoder.output_size
            self.obs_normalizer = None
            self.state_mlp_encoder = None
        else:
            self.state_encoder = None
            self.obs_normalizer = ObsNormalizer(state_size) if normalize_obs else None
            if embedding_dim is not None:
                self.state_mlp_encoder = nn.Sequential(nn.Linear(state_size, embedding_dim), nn.Tanh())
                state_width = embedding_dim
            else:
                self.state_mlp_encoder = None
                state_width = state_size

        if type(action_size) is list:
            self.action_encoder = TupleDiscreteEncoder(action_size, embedding_dim)
            action_width = self.action_encoder.output_size
            self.action_mlp_encoder = None
        else:
            self.action_encoder = None
            if embedding_dim is not None:
                self.action_mlp_encoder = nn.Sequential(nn.Linear(action_size, embedding_dim), nn.Tanh())
                action_width = embedding_dim
            else:
                self.action_mlp_encoder = None
                action_width = action_size

        # z is a bare scalar -- embed it rather than concatenating it raw, so its
        # feature width isn't dwarfed by the state/action embedding widths.
        z_embedding_dim = embedding_dim if embedding_dim is not None else hidden_dim
        self.z_encoder = nn.Sequential(nn.Linear(1, z_embedding_dim), nn.Tanh())

        self.net = nn.Sequential(
            nn.Linear(state_width + action_width + z_embedding_dim, hidden_dim),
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

    def forward(self, states, actions, z, **extra):
        encoded_states = self._encode_states(states)
        encoded_actions = self._encode_actions(actions)
        encoded_z = self.z_encoder(z.unsqueeze(-1))

        net_input = torch.cat([encoded_states, encoded_actions, encoded_z], dim=-1)
        B, L = net_input.shape[0], net_input.shape[1]
        out = self.net(net_input.reshape(B * L, -1))
        return out.reshape(B, L)
