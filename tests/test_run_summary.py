import math

import pytest
import wandb

import main

SUMMARY_KEYS = ["final_smoothed_mean_episode_return", "auc_smoothed_mean_episode_return",
                "auc_norm_smoothed_mean_episode_return"]


@pytest.mark.parametrize("algo_name, extra_kwargs", [
    *[(algo, {}) for algo in main.ALGOS],
    ("FIAC", {"lambda_coef": 0.5, "lambda_actor": 0.9}),
])
def test_run_logs_smoothed_return_summary(algo_name, extra_kwargs, monkeypatch, tmp_path):
    # offline wandb run written under tmp_path: real run summary, no network
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")

    # read the summary just before the run is closed (wandb.run is None afterwards)
    captured = {}
    original_finish = wandb.finish

    def capturing_finish(*args, **kwargs):
        captured.update({key: wandb.run.summary[key] for key in SUMMARY_KEYS})
        return original_finish(*args, **kwargs)

    monkeypatch.setattr(main.wandb, "finish", capturing_finish)

    # minimal config: 8 envs x 16 steps x 5 iterations
    main.run(env_name="CartPole-v1", algo_name=algo_name, batch_size=8, hidden_dim=16,
             total_timesteps=8 * 16 * 5, rollout_length=16, eval_batch_size=2, eval_interval=2,
             eval_rollout_length=16, embedding_dim=8, future_window_k=2, seed=0,
             smooth_alpha=0.5, wandb_project="FIAC-test",
             **extra_kwargs)

    assert set(captured) == set(SUMMARY_KEYS)
    assert all(math.isfinite(value) for value in captured.values())
    # CartPole gives reward 1 per step, so returns are positive
    assert captured["final_smoothed_mean_episode_return"] > 0
    assert captured["auc_smoothed_mean_episode_return"] > 0
    # timestep span is (5 - 1) iterations x 8 envs x 16 steps
    assert math.isclose(captured["auc_norm_smoothed_mean_episode_return"],
                        captured["auc_smoothed_mean_episode_return"] / (4 * 8 * 16))
