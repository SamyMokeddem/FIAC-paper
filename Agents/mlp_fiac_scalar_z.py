import torch

from Models import DiscretActorNetwork, ContinuousActorNetwork, FValueScalarZNetwork


class MLP_FutureInformedScalarZ_Agent:
    def __init__(self, obs_dim, action_space, action_size, hidden_dim=256, lr_actor=3e-4,
                 lr_critic=3e-4, embedding_dim=128, normalize_obs=True, lambda_coef=0.0):
        assert action_space in ("discrete", "continuous")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if action_space == "discrete":
            action_input_size = [action_size]
            self.actor = DiscretActorNetwork(obs_dim, action_size, hidden_dim,
                                              embedding_dim=embedding_dim,
                                              normalize_obs=normalize_obs).to(self.device)
        else:
            action_input_size = action_size
            self.actor = ContinuousActorNetwork(obs_dim, action_size, hidden_dim,
                                                 normalize_obs=normalize_obs).to(self.device)

        self.critic_net = FValueScalarZNetwork(obs_dim, action_input_size,
                                                  hidden_dim=hidden_dim, embedding_dim=embedding_dim,
                                                  normalize_obs=normalize_obs).to(self.device)

        self.action_space = action_space
        self.action_size = action_size
        self.lambda_coef = lambda_coef

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic_net.parameters(), lr=lr_critic)

    def critic(self, states, actions, z):
        if self.action_space == "discrete":
            actions = actions.unsqueeze(-1)
        return self.critic_net(states, actions, z)

    def update_obs_stats(self, obs):
        if self.actor.obs_normalizer is not None:
            self.actor.obs_normalizer(obs, train=True)
        if self.critic_net.obs_normalizer is not None:
            self.critic_net.obs_normalizer(obs, train=True)
