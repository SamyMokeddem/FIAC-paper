import torch
import torch.nn as nn
import wandb


def train(sampler, agent, gamma, episodes, rollout_length,
          eval_sampler=None, eval_interval=None, eval_rollout_length=None, entropy_coef=0.0):
    """
    Same as F_TD_AC_Info.py's F(s,a,z) critic (z = terminal reward of the current
    rollout's episode, broadcast across all L timesteps), except z is masked to 0.0 at
    the rollout's first timestep (t=0). Tailored for UmbrellaChain-style envs, where each
    rollout is exactly one episode and z is the episode's terminal (informative) reward
    in {+1, -1}: feeding z at t=0 leaks that outcome before it has actually happened
    within the episode (the umbrella-choice outcome is only realized at the final step).
    Zeroing z at t=0 -- 0.0 falling outside the {+1, -1} reward domain -- gives the critic
    a distinguishable "no information yet" padding value at the episode's start while
    every later timestep still sees the real (already-determined-by-then) z.

    Args:
        sampler: The rollout collector. Must expose `collect(agent, rollout_length)`
            returning (states_roll, actions_roll, rewards_roll, dones_roll,
            next_states_roll, next_actions_roll, next_dones_roll).
        agent: The agent to be trained. Must expose `actor`, `critic`, `lambda_coef`,
            `actor_optimizer` and `critic_optimizer`.
        gamma: Discount factor.
        episodes: Number of rollout-collection + training iterations.
        rollout_length: Number of timesteps to collect per rollout.
        eval_sampler: Optional separate rollout collector used for no-gradient evaluation.
        eval_interval: If `eval_sampler` is given, run an evaluation pass every this many
            episodes (including episode 0, as a baseline).
        eval_rollout_length: Number of timesteps to collect per evaluation rollout.
        entropy_coef: Weight of the entropy bonus added to the actor loss.

    Assumes a wandb run is already active (see `wandb.init(...)`); logs per-episode metrics.
    """
    return_curve = []
    for episode in range(episodes):
        (states_roll, actions_roll, rewards_roll, dones_roll,
         next_states_roll, next_actions_roll, next_dones_roll) = sampler.collect(agent, rollout_length)

        # z: terminal reward of each env's episode (reward at the step where
        # next_dones_roll first turns True), 0 if no done occurs within the rollout.
        # One scalar per env, broadcast across all L timesteps, except t=0 which is
        # masked to the 0.0 padding value (see docstring).
        B = rewards_roll.shape[0]
        has_done = next_dones_roll.bool().any(dim=1)  # (B,)
        done_idx = next_dones_roll.bool().float().argmax(dim=1)  # (B,) first True index (0 if none)
        z_per_env = torch.where(has_done, rewards_roll.gather(1, done_idx.unsqueeze(1)).squeeze(1),
                                 torch.zeros(B, device=rewards_roll.device))  # (B,)
        z_roll = z_per_env.unsqueeze(1).expand(-1, rollout_length).clone()  # (B, L)
        z_roll[:, 0] = 0.0  # pad t=0: outcome not yet realized within this episode

        mse_loss = nn.MSELoss()
        # Backward-view TD(lambda): G_t = r_t + gamma * [(1-lambda)*F(s_t+1,...) + lambda*G_t+1] * (1-done_t)
        with torch.no_grad():
            next_values = agent.critic(
                next_states_roll, next_actions_roll, z_roll
            ) * (1 - next_dones_roll)  # (B, L)
            G_t_lambda = torch.zeros_like(rewards_roll)
            future_return = next_values[:, -1]  # no G_t+1 past the rollout; seed with F(s_L, ...)
            for t in reversed(range(rollout_length)):
                bootstrap_mix = (1 - agent.lambda_coef) * next_values[:, t] + agent.lambda_coef * future_return
                G_t_lambda[:, t] = rewards_roll[:, t] + gamma * bootstrap_mix * (1 - dones_roll[:, t])
                future_return = G_t_lambda[:, t]

        target_values = G_t_lambda
        predicted_values = agent.critic(states_roll, actions_roll, z_roll)
        critic_loss = mse_loss(predicted_values * (1 - dones_roll), target_values * (1 - dones_roll))

        # collect() samples actions under torch.no_grad() (no autograd graph); recompute
        # log_probs/entropies here to attach a graph for the actor's gradient. The agent's
        # weights haven't changed since collection, so this gives the same values, now
        # differentiable.
        log_probs, entropies = agent.actor.log_prob(states_roll, actions_roll)
        advantages = predicted_values.detach()  # TODO: add baseline to compute real advantages
        per_step_loss = -log_probs * advantages - entropy_coef * entropies
        actor_loss = (per_step_loss * (1 - dones_roll)).mean()

        agent.actor_optimizer.zero_grad()
        actor_loss.backward()
        agent.actor_optimizer.step()

        agent.critic_optimizer.zero_grad()
        critic_loss.backward()
        agent.critic_optimizer.step()

        discount = gamma ** torch.arange(rollout_length, device=rewards_roll.device, dtype=rewards_roll.dtype)
        episode_returns = (rewards_roll * (1 - dones_roll)).sum(dim=1)
        mean_return = episode_returns.mean().item()
        min_return = episode_returns.min().item()
        max_return = episode_returns.max().item()
        mean_discounted_return = (rewards_roll * discount * (1 - dones_roll)).sum(dim=1).mean().item()
        mean_length = (1 - dones_roll).sum(dim=1).mean().item()
        mean_entropy = (entropies.detach() * (1 - dones_roll)).sum(dim=1).mean().item() / mean_length
        timestep = (episode + 1) * sampler.num_envs * rollout_length
        wandb.log({
            "timestep": timestep,
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "mean_episode_return": mean_return,
            "min_episode_return": min_return,
            "max_episode_return": max_return,
            "mean_discounted_episode_return": mean_discounted_return,
            "mean_episode_length": mean_length,
            "mean_entropy": mean_entropy,
        }, step=episode)
        return_curve.append((timestep, mean_return))

        if eval_sampler is not None and eval_interval is not None and episode % eval_interval == 0:
            with torch.no_grad():
                (eval_states, eval_actions, eval_rewards, eval_dones,
                 eval_next_states, eval_next_actions, eval_next_dones) = eval_sampler.collect(agent, eval_rollout_length)
                _, eval_entropies = agent.actor.log_prob(eval_states, eval_actions)

            eval_discount = gamma ** torch.arange(eval_rollout_length, device=eval_rewards.device, dtype=eval_rewards.dtype)
            eval_length = (1 - eval_dones).sum(dim=1).mean().item()
            eval_episode_returns = (eval_rewards * (1 - eval_dones)).sum(dim=1)
            eval_return = eval_episode_returns.mean().item()
            eval_min_return = eval_episode_returns.min().item()
            eval_max_return = eval_episode_returns.max().item()
            eval_discounted_return = (eval_rewards * eval_discount * (1 - eval_dones)).sum(dim=1).mean().item()
            eval_mean_entropy = (eval_entropies * (1 - eval_dones)).sum(dim=1).mean().item() / eval_length
            wandb.log({
                "timestep": timestep,
                "eval/mean_episode_return": eval_return,
                "eval/min_episode_return": eval_min_return,
                "eval/max_episode_return": eval_max_return,
                "eval/mean_discounted_episode_return": eval_discounted_return,
                "eval/mean_episode_length": eval_length,
                "eval/mean_entropy": eval_mean_entropy,
                **{f"eval/{k}": v for k, v in eval_sampler.episode_metrics.items()},
            }, step=episode)

    return actor_loss.item(), critic_loss.item(), return_curve
