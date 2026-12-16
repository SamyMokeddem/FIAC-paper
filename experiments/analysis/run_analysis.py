"""wandb analysis: rank runs by an end-of-run summary score, download histories only for
the k best hyperparameter combos of each (env variant, algorithm), plot one panel per variant.

Usage:
    python experiments/analysis/run_analysis.py --config experiments/analysis/configs/<name>.json [--project entity/project]

Writes, under experiments/analysis/results/<name>/: selection.csv (the kept combos, their
hyperparameters, scores and run_ids) and one <plot name>_<metric>.pdf per entry of "plots".
See configs/Figure1-CartPole.json for the config schema.

Optional "curve_field": a run field whose value replaces the algorithm name, so each of its values
is ranked and drawn as its own curve -- e.g. "k_combo" gives one curve per future-window feature z
(Figure 2).

Combos are ranked by the IQM over seeds of the summary score, with a 10th/90th percentile
bootstrap band in selection.csv (score_iqm, score_p10, score_p90).

Two-metric ranking (optional): "tie_break_by" names a second summary score and "tie_tolerance"
a relative tolerance (default 0.05 = 5%). Among the combos whose rank_by IQM is within that
tolerance of the best, the one with the best tie_break_by IQM ranks first; the next rank repeats
this on the remaining combos. selection.csv then also has tie_score_iqm/p10/p90 and n_tied (how
many combos were within the tolerance at that pick).

Steps: data.fetch_runs (config + summary, no history) -> selection.select_top_k ->
data.fetch_histories (selected runs only) -> plotting.plot_variants.
"""
import argparse
import json
import os

from data import fetch_histories, fetch_runs
from plotting import clean, plot_variants, save_table
from selection import filter_variants, select_top_k, variant_keys

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# Logged by main.py at the end of every run since 2026-10-02 (Algos/return_summary.py)
DEFAULT_RANK_BY = "auc_smoothed_mean_episode_return"
# relative tolerance on the rank_by IQM within which "tie_break_by" decides (5%)
DEFAULT_TIE_TOLERANCE = 0.05


def run(config_path, project=None):
    with open(config_path) as f:
        cfg = json.load(f)
    if project:
        cfg["project"] = project

    name = cfg.get("name") or os.path.splitext(os.path.basename(config_path))[0]
    variant_fields = cfg.get("variant_fields", ["env"])
    if not 1 <= len(variant_fields) <= 2:
        raise ValueError(f"{config_path}: 'variant_fields' takes 1 or 2 fields, got {variant_fields}")
    if not cfg.get("plots"):
        raise ValueError(f"{config_path}: 'plots' must contain at least one plot spec")
    rank_by = cfg.get("rank_by", DEFAULT_RANK_BY)
    tie_break_by = cfg.get("tie_break_by")
    tie_tolerance = cfg.get("tie_tolerance", DEFAULT_TIE_TOLERANCE)
    if tie_break_by and not 0 <= tie_tolerance < 1:
        raise ValueError(f"{config_path}: 'tie_tolerance' is relative, in [0, 1), got {tie_tolerance}")
    top_k = cfg.get("top_k", 1)
    variants = cfg.get("variants")

    runs_df = fetch_runs(cfg["project"], cfg.get("filters", {}),
                         [rank_by] + ([tie_break_by] if tie_break_by else []))
    if runs_df.empty:
        print(f"[{name}] No runs matched the given filters, nothing to plot.")
        return
    missing_fields = [f for f in variant_fields + ["algorithm"] if f not in runs_df]
    if missing_fields:
        raise ValueError(f"{config_path}: fields {missing_fields} are in no run's config "
                         f"(available: {sorted(runs_df.columns)})")

    if cfg.get("curve_field"):
        runs_df["algorithm"] = runs_df[cfg["curve_field"]]
    if variants:
        runs_df = filter_variants(runs_df, variant_fields, variants)
    selected = select_top_k(runs_df, variant_fields, cfg.get("hp_cols", []), rank_by, top_k,
                            tie_break_by=tie_break_by, tie_tolerance=tie_tolerance)
    if selected.empty:
        print(f"[{name}] No run has '{rank_by}' in its summary, nothing to plot.")
        return

    run_ids = sorted({rid for ids in selected["run_ids"] for rid in ids})
    histories, n_downloaded = fetch_histories(cfg["project"], run_ids)

    out_dir = os.path.join(RESULTS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    save_table(selected, os.path.join(out_dir, "selection.csv"))
    keys = variant_keys(selected, variant_fields, variants)
    written = ["selection.csv"]
    for plot_cfg in cfg["plots"]:
        metric = plot_cfg["metric"]
        # "formats": file types to write each figure in, e.g. ["pdf", "png"]
        for fmt in cfg.get("formats", ["pdf"]):
            filename = f"{plot_cfg.get('name', 'plot')}_{clean(metric)}.{fmt}"
            n_curves = plot_variants(selected, histories, metric, variant_fields, keys,
                                     os.path.join(out_dir, filename), x=cfg.get("x", "_step"),
                                     x_label=cfg.get("x_label", "update step"),
                                     smooth_window=plot_cfg.get("smooth_window"))
            written.append(f"{filename} ({n_curves} curves)")

    ranking = rank_by + (f", ties within {tie_tolerance:.0%} broken by '{tie_break_by}'" if tie_break_by else "")
    print(f"[{name}] Ranked {len(runs_df)} runs by '{ranking}', kept {len(selected)} combos "
          f"({len(run_ids)} runs; {n_downloaded} histories downloaded, the rest cached).")
    print(f"[{name}] Wrote to {out_dir}/:")
    for w in written:
        print(f"  - {w}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to an analysis config.")
    parser.add_argument("--project", type=str, default=None,
                        help="wandb [entity/]project to read, overriding the config's 'project'")
    args = parser.parse_args()
    run(args.config, args.project)


if __name__ == "__main__":
    main()
