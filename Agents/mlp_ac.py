import torch

from Models import DiscretActorNetwork, ContinuousActorNetwork, ValueNetwork


class MLP_ActorCritic_Agent:
    def __init__(self, obs_dim, action_space, action_size, critic_type,
                 hidden_dim=256, lr_actor=3e-4, lr_critic=3e-4, embedding_dim=128,
                 normalize_obs=True, lambda_coef=0.0):
        assert action_space in ("discrete", "continuous")
        assert critic_type in ("v", "q")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if critic_type == "v":
            action_input_size = None
        elif action_space == "discrete":
            action_input_size = [action_size]
        else:
            action_input_size = action_size

        if action_space == "discrete":
            self.actor = DiscretActorNetwork(obs_dim, action_size, hidden_dim,
                                              embedding_dim=embedding_dim,
                                              normalize_obs=normalize_obs).to(self.device)
        else:
            self.actor = ContinuousActorNetwork(obs_dim, action_size, hidden_dim,
                                                 normalize_obs=normalize_obs).to(self.device)
        self.critic_net = ValueNetwork(obs_dim, action_input_size, hidden_dim=hidden_dim,
                                         embedding_dim=embedding_dim,
                                         normalize_obs=normalize_obs).to(self.device)

        self.action_space = action_space
        self.critic_type = critic_type
        self.action_size = action_size
        self.lambda_coef = lambda_coef

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic_net.parameters(), lr=lr_critic)

    def critic(self, batch, actions=None):
        if actions is not None and self.action_space == "discrete":
            actions = actions.unsqueeze(-1)
        return self.critic_net(batch, actions)

    def update_obs_stats(self, obs):
        if self.actor.obs_normalizer is not None:
            self.actor.obs_normalizer(obs, train=True)
        if self.critic_net.obs_normalizer is not None:
            self.critic_net.obs_normalizer(obs, train=True)
