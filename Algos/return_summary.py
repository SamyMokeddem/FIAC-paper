import numpy as np


def ema(values, alpha):
    """Debiased exponential moving average (same smoothing as the wandb UI slider).

    s_t = alpha * s_{t-1} + (1 - alpha) * x_t, divided by (1 - alpha^t) so the early values
    aren't pulled towards the zero initialization. alpha=0 returns the raw series.
    """
    values = np.asarray(values, dtype=float)
    smoothed = np.empty_like(values)
    s = 0.0
    for t, x in enumerate(values, start=1):
        s = alpha * s + (1 - alpha) * x
        smoothed[t - 1] = s / (1 - alpha ** t) if alpha > 0 else s
    return smoothed


def summarize_return_curve(timesteps, returns, smooth_alpha):
    """End-of-run scalars of the EMA-smoothed return curve, meant for wandb.run.summary.

    final: last value of the smoothed curve. auc: trapezoidal area under the smoothed curve vs.
    timestep. auc_norm: auc divided by the timestep span, i.e. the time-averaged smoothed return,
    comparable across runs with different batch_size / rollout_length / episodes.
    """
    timesteps = np.asarray(timesteps, dtype=float)
    smoothed = ema(returns, smooth_alpha)
    if len(smoothed) < 2:
        auc, auc_norm = float("nan"), float("nan")
    else:
        auc = float(np.trapezoid(smoothed, timesteps))
        auc_norm = auc / (timesteps[-1] - timesteps[0])
    return {
        "final_smoothed_mean_episode_return": float(smoothed[-1]) if len(smoothed) else float("nan"),
        "auc_smoothed_mean_episode_return": auc,
        "auc_norm_smoothed_mean_episode_return": auc_norm,
    }
