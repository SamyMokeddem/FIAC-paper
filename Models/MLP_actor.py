import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from .tuple_discrete_encoder import TupleDiscreteEncoder
from .obs_normalizer import ObsNormalizer

def _init_layer(layer, gain):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)

class DiscretActorNetwork(nn.Module):
    def __init__(self, input_size, action_size, hidden_dim=256, embedding_dim=128,
                 normalize_obs=False, **kwargs):
        super().__init__()

        if type(input_size) is list:
            self.encoder = TupleDiscreteEncoder(input_size, embedding_dim)
            trunk_input_size = self.encoder.output_size
            self.obs_normalizer = None
        else:
            self.encoder = None
            trunk_input_size = input_size
            self.obs_normalizer = ObsNormalizer(input_size) if normalize_obs else None

        self.net = nn.Sequential(
            nn.Linear(trunk_input_size, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_size)
        )
        tanh_gain = nn.init.calculate_gain('tanh')
        _init_layer(self.net[0], tanh_gain)
        _init_layer(self.net[2], tanh_gain)
        _init_layer(self.net[4], tanh_gain)
        _init_layer(self.net[6], 0.01)

    def _encode(self, batch):
        if self.obs_normalizer is not None:
            batch = self.obs_normalizer(batch, train=False)
        return self.encoder(batch) if self.encoder is not None else batch

    def forward(self, batch):
        B, L = batch.shape[0], batch.shape[1]
        logits = self.net(self._encode(batch).reshape(B * L, -1))
        dists = Categorical(logits=logits)
        actions = dists.sample()
        log_probs = dists.log_prob(actions)
        entropies = dists.entropy()

        return actions.reshape(B, L), log_probs.reshape(B, L), entropies.reshape(B, L)

    def log_prob(self, batch, actions):
        B, L = batch.shape[0], batch.shape[1]
        logits = self.net(self._encode(batch).reshape(B * L, -1))
        dists = Categorical(logits=logits)
        log_probs = dists.log_prob(actions.reshape(B * L))
        entropies = dists.entropy()
        return log_probs.reshape(B, L), entropies.reshape(B, L)


class ContinuousActorNetwork(nn.Module):
    def __init__(self, input_size, action_size, hidden_dim=256, normalize_obs=False, **kwargs):
        super().__init__()
        self.obs_normalizer = ObsNormalizer(input_size) if normalize_obs else None
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_size)
        )
        tanh_gain = nn.init.calculate_gain('tanh')
        _init_layer(self.net[0], tanh_gain)
        _init_layer(self.net[2], tanh_gain)
        _init_layer(self.net[4], tanh_gain)
        _init_layer(self.net[6], 0.01)
        self.log_std = nn.Parameter(torch.zeros(action_size))

    def _encode(self, batch):
        if self.obs_normalizer is not None:
            batch = self.obs_normalizer(batch, train=False)
        return batch

    def forward(self, batch):
        batch = self._encode(batch)
        B, L = batch.shape[0], batch.shape[1]
        mean = self.net(batch.reshape(B * L, -1))
        dists = Normal(mean, self.log_std.exp())
        actions = dists.sample()
        log_probs = dists.log_prob(actions).sum(-1)
        entropies = dists.entropy().sum(-1)

        return actions.reshape(B, L, -1), log_probs.reshape(B, L), entropies.reshape(B, L)

    def log_prob(self, batch, actions):
        batch = self._encode(batch)
        B, L = batch.shape[0], batch.shape[1]
        mean = self.net(batch.reshape(B * L, -1))
        dists = Normal(mean, self.log_std.exp())
        log_probs = dists.log_prob(actions.reshape(B * L, -1)).sum(-1)
        entropies = dists.entropy().sum(-1)
        return log_probs.reshape(B, L), entropies.reshape(B, L)