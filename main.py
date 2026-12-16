import argparse
import json
import math

import gymnasium as gym
import numpy as np
import torch
import wandb

from Envs import make_env
from Sampler import SyncVector
from Agents import MLP_ActorCritic_Agent, MLP_FutureInformed_Agent, MLP_FutureInformedScalarZ_Agent
from Algos import a2c_train, q_td_ac_train, v_td_ac_train, f_td_ac_train, f_td_ac_info_train, \
    f_td_ac_info_masked_train, summarize_return_curve

# The actor/critic MLPs here are small enough that PyTorch's default intra-op thread
# pool (all visible cores) is pure overhead, not speedup -- and it multiplies badly when
# several training runs execute concurrently (see experiments/runner/run_batch.sh).
torch.set_num_threads(1)

ALGOS = ["A2C", "V_TD_AC", "Q_TD_AC", "FIAC", "FIAC_scalar_z", "FIAC_scalar_masked"]

TRAIN_FNS = {
    "A2C": a2c_train,
    "V_TD_AC": v_td_ac_train,
    "Q_TD_AC": q_td_ac_train,
    "FIAC": f_td_ac_train,
    "FIAC_scalar_z": f_td_ac_info_train,
    "FIAC_scalar_masked": f_td_ac_info_masked_train,
}


def run(env_name="CartPole-v1", algo_name="A2C", batch_size=256, hidden_dim=256, lr=1e-4,
        lr_actor=None, lr_critic=None, total_timesteps=1e6, rollout_length=128,
        eval_batch_size=16, eval_interval=50, eval_rollout_length=128, embedding_dim=128,
        run_name=None, seed=None, env_kwargs=None, entropy_coef=0.0,
        future_window_k=0, future_window_k_state=None, future_window_k_action=None,
        future_window_k_reward=None, lambda_coef=0.0, lambda_actor=None, gamma=0.99,
        smooth_alpha=0.9, wandb_project="FIAC", wandb_entity=None):
    # lr_actor/lr_critic fall back to the common lr when left unset
    if lr_actor is None:
        lr_actor = lr
    if lr_critic is None:
        lr_critic = lr
    # future_window_k_state/action/reward fall back to the common future_window_k when left unset
    if future_window_k_state is None:
        future_window_k_state = future_window_k
    if future_window_k_action is None:
        future_window_k_action = future_window_k
    if future_window_k_reward is None:
        future_window_k_reward = future_window_k
    if env_kwargs is None:
        env_kwargs = {}

    train_seeds, eval_seeds = None, None
    if seed is not None:
        # covers both network init and action sampling, which both draw from torch's global RNG
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # two disjoint blocks of per-sub-env seeds derived from the master seed, so train
        # and eval sub-envs each get distinct initial states instead of all sharing one seed
        train_seq, eval_seq = np.random.SeedSequence(seed).spawn(2)
        train_seeds = train_seq.generate_state(batch_size).tolist()
        eval_seeds = eval_seq.generate_state(eval_batch_size).tolist()

    env, input_type, action_type, obs_dim, action_size = make_env(env_name, env_kwargs)

    # number of rollout-collection updates needed to reach total_timesteps, rounded up
    episodes = math.ceil(total_timesteps / (batch_size * rollout_length))

    def make_env_fn():
        return gym.make(env_name, **env_kwargs)

    # training sampler: the only one allowed to update the agent's observation-normalization
    # statistics, since it is the only one that sees fresh observations
    sampler = SyncVector(make_env_fn, batch_size, action_space=action_type,
                         action_size=action_size, obs_dim=obs_dim, seeds=train_seeds,
                         update_stats=True)
    # evaluation sampler: eval observations must never shift the normalization statistics
    eval_sampler = SyncVector(make_env_fn, eval_batch_size, action_space=action_type,
                              action_size=action_size, obs_dim=obs_dim, seeds=eval_seeds,
                              update_stats=False)

    if algo_name in ("A2C", "V_TD_AC", "Q_TD_AC"):
        agent = MLP_ActorCritic_Agent(obs_dim, action_type, action_size,
                                      critic_type="q" if algo_name == "Q_TD_AC" else "v",
                                      lr_actor=lr_actor, lr_critic=lr_critic, hidden_dim=hidden_dim,
                                      embedding_dim=embedding_dim, lambda_coef=lambda_coef)
    elif algo_name == "FIAC":
        agent = MLP_FutureInformed_Agent(obs_dim, action_type, action_size,
                                         future_window_k_state, future_window_k_action, future_window_k_reward,
                                         lr_actor=lr_actor, lr_critic=lr_critic, hidden_dim=hidden_dim,
                                         embedding_dim=embedding_dim, lambda_coef=lambda_coef,
                                         lambda_actor=lambda_actor)
    elif algo_name in ("FIAC_scalar_z", "FIAC_scalar_masked"):
        agent = MLP_FutureInformedScalarZ_Agent(obs_dim, action_type, action_size,
                                                lr_actor=lr_actor, lr_critic=lr_critic, hidden_dim=hidden_dim,
                                                embedding_dim=embedding_dim, lambda_coef=lambda_coef)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    wandb.init(entity=wandb_entity, project=wandb_project, name=run_name, config={
        "env": env_name,
        "algorithm": algo_name,
        "action_type": action_type,
        "obs_type": input_type,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "embedding_dim": embedding_dim,
        "lr": lr,
        "lr_actor": lr_actor,
        "lr_critic": lr_critic,
        "total_timesteps": total_timesteps,
        "rollout_length": rollout_length,
        "episodes": episodes,
        "seed": seed,
        "env_kwargs": env_kwargs,
        "entropy_coef": entropy_coef,
        "future_window_k": future_window_k,
        "future_window_k_state": future_window_k_state,
        "future_window_k_action": future_window_k_action,
        "future_window_k_reward": future_window_k_reward,
        "lambda_coef": lambda_coef,
        "lambda_actor": lambda_actor,
        "gamma": gamma,
        "smooth_alpha": smooth_alpha,
    })

    actor_loss, critic_loss, return_curve = TRAIN_FNS[algo_name](sampler,
                                                                 agent,
                                                                 gamma=gamma,
                                                                 episodes=episodes,
                                                                 rollout_length=rollout_length,
                                                                 eval_sampler=eval_sampler,
                                                                 eval_interval=eval_interval,
                                                                 eval_rollout_length=eval_rollout_length,
                                                                 entropy_coef=entropy_coef)
    print(f"actor_loss={actor_loss:.4f} critic_loss={critic_loss:.4f}")

    # end-of-run scalars of the EMA-smoothed train return curve, used to rank sweep configs
    timesteps, returns = zip(*return_curve)
    return_summary = summarize_return_curve(timesteps, returns, smooth_alpha)
    wandb.run.summary.update(return_summary)
    print(" ".join(f"{key}={value:.4f}" for key, value in return_summary.items()))

    wandb.finish()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="Future-Informed Actor-Critic (FIAC) and baselines")
    args.add_argument("--env_name", type=str, default="CartPole-v1")
    args.add_argument("--algo", type=str, default="A2C", choices=ALGOS)
    args.add_argument("--batch_size", type=int, default=256, help="number of parallel environments")
    args.add_argument("--hidden_dim", type=int, default=256)
    args.add_argument("--lr", type=float, default=1e-4)
    args.add_argument("--lr_actor", type=float, default=None, help="defaults to --lr")
    args.add_argument("--lr_critic", type=float, default=None, help="defaults to --lr")
    args.add_argument("--total_timesteps", type=int, default=int(1e6))
    args.add_argument("--rollout_length", type=int, default=128, help="horizon T of each collected rollout")
    args.add_argument("--eval_batch_size", type=int, default=16)
    args.add_argument("--eval_interval", type=int, default=50, help="evaluate every this many updates")
    args.add_argument("--eval_rollout_length", type=int, default=128)
    args.add_argument("--embedding_dim", type=int, default=128, help="embedding size of discrete states/actions")
    args.add_argument("--entropy_coef", type=float, default=0.0, help="entropy bonus weight beta")
    # FIAC only: window length K of the future states/actions/rewards in z_t (0 = not in z_t)
    args.add_argument("--future_window_k", type=int, default=0)
    args.add_argument("--future_window_k_state", type=int, default=None, help="defaults to --future_window_k")
    args.add_argument("--future_window_k_action", type=int, default=None, help="defaults to --future_window_k")
    args.add_argument("--future_window_k_reward", type=int, default=None, help="defaults to --future_window_k")
    args.add_argument("--lambda_coef", type=float, default=0.0, help="lambda of the critic's TD(lambda) target")
    # FIAC only: lambda of the actor's TD(lambda) PG weight; unset = weight by the critic's F(s,a,z)
    args.add_argument("--lambda_actor", type=float, default=None)
    args.add_argument("--gamma", type=float, default=0.99)
    args.add_argument("--smooth_alpha", type=float, default=0.9,
                      help="EMA factor of the end-of-run return summary")
    args.add_argument("--run_name", type=str, default=None)
    args.add_argument("--wandb_project", type=str, default="FIAC")
    args.add_argument("--wandb_entity", type=str, default=None, help="defaults to your wandb default entity")
    args.add_argument("--seed", type=int, default=None)
    args.add_argument("--env_kwargs", type=str, default="{}", help="JSON dict passed to gym.make")
    args = args.parse_args()

    run(env_name=args.env_name,
        algo_name=args.algo,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        total_timesteps=args.total_timesteps,
        rollout_length=args.rollout_length,
        eval_batch_size=args.eval_batch_size,
        eval_interval=args.eval_interval,
        eval_rollout_length=args.eval_rollout_length,
        embedding_dim=args.embedding_dim,
        entropy_coef=args.entropy_coef,
        future_window_k=args.future_window_k,
        future_window_k_state=args.future_window_k_state,
        future_window_k_action=args.future_window_k_action,
        future_window_k_reward=args.future_window_k_reward,
        lambda_coef=args.lambda_coef,
        lambda_actor=args.lambda_actor,
        gamma=args.gamma,
        smooth_alpha=args.smooth_alpha,
        run_name=args.run_name,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        seed=args.seed,
        env_kwargs=json.loads(args.env_kwargs))
