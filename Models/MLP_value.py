import torch
import torch.nn as nn
import torch.nn.functional as F

from .tuple_discrete_encoder import TupleDiscreteEncoder
from .obs_normalizer import ObsNormalizer


class ValueNetwork(nn.Module):
    def __init__(self, input_size, action_input_size=None, hidden_dim=256,
                 embedding_dim=128, normalize_obs=False, **kwargs):
        super().__init__()

        if type(input_size) is list:
            self.obs_encoder = TupleDiscreteEncoder(input_size, embedding_dim)
            obs_width = self.obs_encoder.output_size
            self.obs_normalizer = None
        else:
            self.obs_encoder = None
            obs_width = input_size
            self.obs_normalizer = ObsNormalizer(input_size) if normalize_obs else None

        if type(action_input_size) is list:
            self.action_encoder = TupleDiscreteEncoder(action_input_size, embedding_dim)
            action_width = self.action_encoder.output_size
        elif action_input_size is None:
            self.action_encoder = None
            action_width = 0
        else:
            self.action_encoder = None
            action_width = action_input_size

        self.net = nn.Sequential(
            nn.Linear(obs_width + action_width, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def _encode_obs(self, batch):
        if self.obs_normalizer is not None:
            batch = self.obs_normalizer(batch, train=False)
        return self.obs_encoder(batch) if self.obs_encoder is not None else batch

    def _encode_action(self, actions):
        return self.action_encoder(actions) if self.action_encoder is not None else actions

    def forward(self, batch, actions=None, **extra):
        encoded_batch = self._encode_obs(batch)
        if actions is None:
            net_input = encoded_batch
        else:
            encoded_actions = self._encode_action(actions)
            net_input = torch.cat([encoded_batch, encoded_actions], dim=-1)
        B, L = net_input.shape[0], net_input.shape[1]
        out = self.net(net_input.reshape(B * L, -1))
        return out.reshape(B, L)
