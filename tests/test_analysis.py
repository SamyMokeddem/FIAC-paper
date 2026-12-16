import math
import os

import numpy as np
import pandas as pd
import pytest

ANALYSIS = os.path.join(os.path.dirname(__file__), "..", "experiments", "analysis")
RANK_BY = "auc_smoothed_mean_episode_return"


@pytest.fixture
def selection(monkeypatch):
    # experiments/analysis is a folder of scripts, not a package: import like its CLI does
    monkeypatch.syspath_prepend(ANALYSIS)
    import selection
    return selection


def make_runs(rows):
    """rows: (env, map_name, algorithm, lr, seed, score)"""
    df = pd.DataFrame(rows, columns=["env", "map_name", "algorithm", "lr", "seed", RANK_BY])
    df["run_id"] = [f"r{i}" for i in range(len(df))]
    return df


def test_keeps_top_k_combos_ranked_by_seed_iqm(selection):
    scores = {
        # lr=1e-3 has the best mean (one outlier seed) but the worst IQM: ranking must use the IQM
        1e-3: [1.0, 1.0, 1.0, 40.0],
        1e-4: [6.0, 6.0, 6.0, 6.0],
        5e-4: [7.0, 7.0, 7.0, 7.0],
    }
    runs = make_runs([("FrozenLake-v1", None, "A2C", lr, s, v)
                      for lr, values in scores.items() for s, v in enumerate(values)])
    selected = selection.select_top_k(runs, ["env"], ["lr"], RANK_BY, top_k=2)
    assert selected["lr"].tolist() == [5e-4, 1e-4]
    assert selected["rank"].tolist() == [1, 2]
    assert selected["n_seeds"].tolist() == [4, 4]
    assert sorted(selected["run_ids"].iloc[0]) == ["r10", "r11", "r8", "r9"]
    full = selection.select_top_k(runs, ["env"], ["lr"], RANK_BY, top_k=3)
    assert full["lr"].iloc[2] == 1e-3 and full["score_mean"].iloc[2] > full["score_mean"].iloc[0]


def test_iqm_band_brackets_the_iqm(selection):
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 30.0])
    center, low, high = selection.iqm_band(values)
    assert math.isclose(center, selection.iqm(values))
    assert low <= center <= high and low < high
    assert all(np.isnan(b) for b in selection.iqm_band([3.0])[1:])
    assert selection.iqm_band([2.0, 2.0, 2.0]) == (2.0, 2.0, 2.0)


def test_selection_reports_score_band(selection):
    runs = make_runs([("FrozenLake-v1", None, "A2C", 1e-3, s, float(s)) for s in range(6)])
    row = selection.select_top_k(runs, ["env"], ["lr"], RANK_BY, top_k=1).iloc[0]
    assert row["score_p10"] <= row["score_iqm"] <= row["score_p90"]
    assert math.isclose(row["score_iqm"], selection.iqm(np.arange(6.0)))


def test_groups_by_two_variant_fields_and_algorithm(selection):
    runs = make_runs([
        ("FrozenLake-v1", "4x4", "A2C", 1e-3, 0, 1.0), ("FrozenLake-v1", "4x4", "A2C", 1e-4, 0, 2.0),
        ("FrozenLake-v1", "8x8", "A2C", 1e-3, 0, 3.0), ("FrozenLake-v1", "8x8", "A2C", 1e-4, 0, 1.0),
        ("FrozenLake-v1", "8x8", "FIAC", 1e-3, 0, 5.0),
    ])
    selected = selection.select_top_k(runs, ["env", "map_name"], ["lr"], RANK_BY, top_k=1)
    best = {(r.map_name, r.algorithm): r.lr for r in selected.itertuples()}
    assert best == {("4x4", "A2C"): 1e-4, ("8x8", "A2C"): 1e-3, ("8x8", "FIAC"): 1e-3}


def test_group_with_fewer_than_k_combos_keeps_all(selection):
    runs = make_runs([("FrozenLake-v1", None, "REINFORCE", 1e-3, s, float(s)) for s in range(3)])
    selected = selection.select_top_k(runs, ["env"], ["lr", "lambda_coef"], RANK_BY, top_k=5)
    assert len(selected) == 1
    assert math.isclose(selected["score_mean"].iloc[0], 1.0)
    assert selected["lr"].iloc[0] == 1e-3
    assert np.isnan(selected["lambda_coef"].iloc[0])


def test_runs_without_summary_score_are_skipped(selection, capsys):
    runs = make_runs([
        ("FrozenLake-v1", None, "A2C", 1e-3, 0, np.nan), ("FrozenLake-v1", None, "A2C", 1e-4, 0, 1.0),
    ])
    selected = selection.select_top_k(runs, ["env"], ["lr"], RANK_BY, top_k=3)
    assert selected["lr"].tolist() == [1e-4]
    assert "skipping 1 run(s)" in capsys.readouterr().out


def test_variants_filter_and_order_panels(selection):
    runs = make_runs([
        ("FrozenLake-v1", "4x4", "A2C", 1e-3, 0, 1.0),
        ("FrozenLake-v1", "8x8", "A2C", 1e-3, 0, 1.0),
        ("NoisyFrozenLake-v1", None, "A2C", 1e-3, 0, 1.0),
    ])
    variants = [{"env": "NoisyFrozenLake-v1", "map_name": None}, {"env": "FrozenLake-v1", "map_name": "8x8"}]
    kept = selection.filter_variants(runs, ["env", "map_name"], variants)
    assert kept["run_id"].tolist() == ["r1", "r2"]
    assert selection.variant_keys(kept, ["env", "map_name"], variants) == [
        ("NoisyFrozenLake-v1", None), ("FrozenLake-v1", "8x8")]
    assert selection.variant_keys(runs, ["env", "map_name"]) == [
        ("FrozenLake-v1", "4x4"), ("FrozenLake-v1", "8x8"), ("NoisyFrozenLake-v1", None)]


TIE_BY = "final_smoothed_mean_episode_return"


def make_two_score_runs(combos, n_seeds=4):
    """combos: {lr: (first score, second score)}, the same values on every seed."""
    rows = [("FrozenLake-v1", None, "A2C", lr, s, first, second)
            for lr, (first, second) in combos.items() for s in range(n_seeds)]
    df = pd.DataFrame(rows, columns=["env", "map_name", "algorithm", "lr", "seed", RANK_BY, TIE_BY])
    df["run_id"] = [f"r{i}" for i in range(len(df))]
    return df


# first score: 1e-3 best, 5e-4 within 5% of it, 1e-4 not; second score favours 5e-4 then 1e-4
TWO_SCORES = {1e-3: (1.00, 0.10), 5e-4: (0.97, 0.90), 1e-4: (0.90, 1.00)}


def test_tie_break_ranks_near_best_combos_by_the_second_score(selection):
    runs = make_two_score_runs(TWO_SCORES)
    selected = selection.select_top_k(runs, ["env"], ["lr"], RANK_BY, top_k=3,
                                      tie_break_by=TIE_BY, tie_tolerance=0.05)
    # pick 1: {1e-3, 5e-4} within 5% of 1.00 -> 5e-4 (second score 0.90)
    # pick 2: of {1e-3, 1e-4}, only 1e-3 is within 5% of 1.00 -> 1e-3, then 1e-4
    assert selected["lr"].tolist() == [5e-4, 1e-3, 1e-4]
    assert selected["rank"].tolist() == [1, 2, 3]
    assert selected["n_tied"].tolist() == [2, 1, 1]
    assert selected["tie_score_iqm"].tolist() == pytest.approx([0.90, 0.10, 1.00])


def test_tie_break_with_zero_tolerance_keeps_first_score_order(selection):
    runs = make_two_score_runs(TWO_SCORES)
    plain = selection.select_top_k(runs, ["env"], ["lr"], RANK_BY, top_k=3)
    tied = selection.select_top_k(runs, ["env"], ["lr"], RANK_BY, top_k=3, tie_break_by=TIE_BY, tie_tolerance=0.0)
    assert tied["lr"].tolist() == plain["lr"].tolist() == [1e-3, 5e-4, 1e-4]
    assert "tie_score_iqm" not in plain and "n_tied" not in plain


def test_tie_break_wide_tolerance_and_missing_second_score(selection):
    runs = make_two_score_runs(TWO_SCORES)
    runs.loc[runs["lr"] == 5e-4, TIE_BY] = np.nan  # no second score: loses every tie-break
    selected = selection.select_top_k(runs, ["env"], ["lr"], RANK_BY, top_k=3,
                                      tie_break_by=TIE_BY, tie_tolerance=0.2)
    # all three within 20% of 1.00: 1e-4 (1.00) then 1e-3 (0.10) then 5e-4 (no second score)
    assert selected["lr"].tolist() == [1e-4, 1e-3, 5e-4]
    assert np.isnan(selected["tie_score_iqm"].iloc[2])


def test_figure_widens_to_fit_a_long_legend(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(ANALYSIS)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image
    import plotting

    algos = ["FIAC", "FIAC_scalar_z", "FIAC_scalar_masked"]
    histories, rows = {}, []
    for i, algo in enumerate(algos):
        for rank in (1, 2, 3):
            rid = f"{algo}-{rank}"
            histories[rid] = pd.DataFrame({"_step": np.arange(50), "m": np.linspace(0, 1, 50) * rank})
            rows.append({"env": "NoisyFrozenLake-v1", "algorithm": algo, "rank": rank, "run_ids": [rid]})
    selected = pd.DataFrame(rows)
    out = tmp_path / "plot.png"
    n = plotting.plot_variants(selected, histories, "m", ["env"], [("NoisyFrozenLake-v1",)], str(out))
    assert n == 9
    height_px, width_px = matplotlib.image.imread(out).shape[:2]
    # one panel is 5 in wide; two legend columns of long "FIAC $z_t=(...)$ #1" labels are wider
    assert width_px / 300 > 5.5
