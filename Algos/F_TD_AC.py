import torch
import torch.nn as nn
import wandb

from Sampler.window import build_trajectory_window


def lambda_returns(rewards, dones, next_values, gamma, lam):
    """G_t = r_t + gamma * [(1-lam)*F_t+1 + lam*G_t+1] * (1-done_t), all (B, L), seeded with next_values[:, -1]."""
    G = torch.zeros_like(rewards)
    future_return = next_values[:, -1]
    for t in reversed(range(rewards.shape[1])):
        bootstrap_mix = (1 - lam) * next_values[:, t] + lam * future_return
        G[:, t] = rewards[:, t] + gamma * bootstrap_mix * (1 - dones[:, t])
        future_return = G[:, t]
    return G


def train(sampler, agent, gamma, episodes, rollout_length,
          eval_sampler=None, eval_interval=None, eval_rollout_length=None, entropy_coef=0.0):
    """
    Train the agent using backward-view TD(lambda) actor-critic with an F(s,a,w) critic,
    same bootstrap recurrence as V_TD_AC.py (agent.lambda_coef=0.0 reduces to plain
    one-step TD(0)), but the critic additionally conditions on a k-step window of realized
    future (state, action, reward) triples built from the rollout via
    build_trajectory_window(). The bootstrap is SARSA-style, as in V_TD_AC.py/Q_TD_AC.py:
    `next_actions_roll` is the actual action the behavior policy took (or, for the
    rollout's last step, would take) in `next_states_roll`.

    Two lambdas: the critic regresses onto G_t^lambda with agent.lambda_coef, while the actor's
    policy-gradient weight is G_t^lambda with agent.lambda_actor (same recursion and bootstrap,
    see lambda_returns()). agent.lambda_actor=None keeps the critic's own prediction
    F(s_t, a_t, w_t) as the weight.

    Args:
        sampler: The rollout collector. Must expose `collect(agent, rollout_length)`
            returning (states_roll, actions_roll, rewards_roll, dones_roll,
            next_states_roll, next_actions_roll, next_dones_roll).
        agent: The agent to be trained. Must expose `actor`, `critic`, `k_state`, `k_action`,
            `k_reward`, `k_max`, `lambda_coef`, `lambda_actor`, `actor_optimizer` and
            `critic_optimizer`.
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

        # Each component window is (B, L, k_x+2, ...) -- wide enough to slice out both w_t and
        # w_{t+1} below; slot_valid is shared and sized to the widest component (k_max+2).
        window_states, window_actions, window_rewards, slot_valid = build_trajectory_window(
            states_roll, actions_roll, rewards_roll, next_dones_roll,
            k_state=agent.k_state, k_action=agent.k_action, k_reward=agent.k_reward)

        # w_t: current step's own k_x+1-slot window per component (slot 0 = t). Passed whole --
        # FValueNetwork drops slot 0 internally, this loop does no window slot-0 slicing itself.
        # slot_valid is shared across components at k_max+2 width, so it's sliced to k_max+1
        # here (not to any single component's own k_x+1) -- FValueNetwork drops its slot 0 too,
        # leaving exactly the k_max future slots the shared valid block covers.
        cur_ws, cur_wa = window_states[:, :, :agent.k_state + 1], window_actions[:, :, :agent.k_action + 1]
        cur_wr = window_rewards[:, :, :agent.k_reward + 1]
        cur_valid = slot_valid[:, :, :agent.k_max + 1]
        # w_{t+1}: next step's own k_x+1-slot window per component (slot 0 = t+1) -- w_t shifted
        # by one slot.
        next_ws, next_wa = window_states[:, :, 1:], window_actions[:, :, 1:]
        next_wr = window_rewards[:, :, 1:]
        next_valid = slot_valid[:, :, 1:]

        mse_loss = nn.MSELoss()
        # Backward-view TD(lambda): G_t = r_t + gamma * [(1-lambda)*F(s_t+1,...) + lambda*G_t+1] * (1-done_t)
        with torch.no_grad():
            next_values = agent.critic(
                next_states_roll, next_actions_roll, next_ws, next_wa, next_wr, next_valid
            ) * (1 - next_dones_roll)  # (B, L)
            G_t_lambda = lambda_returns(rewards_roll, dones_roll, next_values, gamma, agent.lambda_coef)

        target_values = G_t_lambda
        predicted_values = agent.critic(states_roll, actions_roll, cur_ws, cur_wa, cur_wr, cur_valid)
        critic_loss = mse_loss(predicted_values * (1 - dones_roll), target_values * (1 - dones_roll))

        # collect() samples actions under torch.no_grad() (no autograd graph); recompute
        # log_probs/entropies here to attach a graph for the actor's gradient. The agent's
        # weights haven't changed since collection, so this gives the same values, now
        # differentiable.
        log_probs, entropies = agent.actor.log_prob(states_roll, actions_roll)
        # PG weight: G_t^lambda_actor, or the critic's own F(s_t, a_t, w_t) when lambda_actor is unset
        # TODO: add baseline to compute real advantages
        if agent.lambda_actor is None:
            advantages = predicted_values.detach()
        else:
            with torch.no_grad():
                advantages = lambda_returns(rewards_roll, dones_roll, next_values, gamma, agent.lambda_actor)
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
