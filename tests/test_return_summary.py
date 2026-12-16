import math

import numpy as np

from Algos.return_summary import ema, summarize_return_curve


def test_ema_of_constant_is_constant():
    # debiasing removes the pull towards the zero initialization
    np.testing.assert_allclose(ema([3.0] * 10, alpha=0.9), 3.0)


def test_ema_alpha_zero_is_raw_series():
    values = [1.0, -2.0, 5.0, 0.5]
    np.testing.assert_allclose(ema(values, alpha=0.0), values)


def test_ema_smooths_step():
    smoothed = ema([0.0] * 5 + [1.0] * 5, alpha=0.5)
    assert smoothed[4] == 0.0
    assert 0.0 < smoothed[5] < 1.0
    assert np.all(np.diff(smoothed[4:]) > 0)


def test_auc_of_constant_curve():
    timesteps = [100, 200, 300, 400]
    summary = summarize_return_curve(timesteps, [2.0] * 4, smooth_alpha=0.9)
    assert math.isclose(summary["final_smoothed_mean_episode_return"], 2.0)
    assert math.isclose(summary["auc_smoothed_mean_episode_return"], 2.0 * 300)
    assert math.isclose(summary["auc_norm_smoothed_mean_episode_return"], 2.0)


def test_single_point_has_nan_auc():
    summary = summarize_return_curve([100], [1.5], smooth_alpha=0.9)
    assert math.isclose(summary["final_smoothed_mean_episode_return"], 1.5)
    assert math.isnan(summary["auc_smoothed_mean_episode_return"])
    assert math.isnan(summary["auc_norm_smoothed_mean_episode_return"])
