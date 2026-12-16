"""Pure pandas run selection: group runs by env variant and algorithm, rank hyperparameter
combos by the IQM over seeds of an end-of-run summary score, keep the top k. Optionally, a
second score breaks near-ties: among the combos within a relative tolerance of the best first
score, the best second score wins.

No wandb or matplotlib dependency.
"""
import numpy as np
import pandas as pd
import scipy.stats

RESULT_COLS = ["rank", "score_iqm", "score_p10", "score_p90", "score_mean", "score_std", "n_seeds", "run_ids"]
# added when a tie-break score is given: its IQM band, and how many combos were tied at the pick
TIE_COLS = ["tie_score_iqm", "tie_score_p10", "tie_score_p90", "n_tied"]


def iqm(x, axis=-1):
    """Interquartile mean: mean of the middle 50% of values."""
    return scipy.stats.trim_mean(x, proportiontocut=0.25, axis=axis)


def iqm_band(values, n_resamples=2000, ci=0.80):
    """(IQM, low, high) of `values`, the bounds a percentile-bootstrap `ci` interval (10th/90th
    percentile at 0.80), as seed_band in plotting.py. NaN bounds with fewer than 2 values.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (iqm(values) if len(values) else np.nan), np.nan, np.nan
    center = iqm(values)
    if np.all(values == values[0]):
        return center, center, center  # scipy's bootstrap returns NaN for a degenerate sample
    res = scipy.stats.bootstrap((values,), iqm, method="percentile", confidence_level=ci,
                                n_resamples=n_resamples, random_state=0)
    return center, res.confidence_interval.low, res.confidence_interval.high


def is_null(value):
    return value is None or (not isinstance(value, (list, dict)) and pd.isna(value))


def same_value(a, b):
    """Equality where two nulls (None/NaN) match, so a variant can say "field not set"."""
    if is_null(a) or is_null(b):
        return is_null(a) and is_null(b)
    return a == b


def variant_mask(df, variant_fields, key):
    """Boolean mask of the rows of `df` belonging to variant `key` (one value per field)."""
    mask = pd.Series(True, index=df.index)
    for field, value in zip(variant_fields, key):
        mask &= df[field].apply(lambda v: same_value(v, value))
    return mask


def filter_variants(runs_df, variant_fields, variants):
    """Keep only the runs of the listed variants (dicts field -> value)."""
    keys = [tuple(v.get(f) for f in variant_fields) for v in variants]
    mask = pd.Series(False, index=runs_df.index)
    for key in keys:
        mask |= variant_mask(runs_df, variant_fields, key)
    return runs_df[mask]


def variant_keys(selected, variant_fields, variants=None):
    """Panel order: the config's `variants` list when given, else every distinct variant in
    `selected`, sorted (nulls last).
    """
    if variants:
        return [tuple(v.get(f) for f in variant_fields) for v in variants]
    keys = selected[list(variant_fields)].drop_duplicates().itertuples(index=False, name=None)
    return sorted(keys, key=lambda k: tuple((is_null(v), "" if is_null(v) else str(v)) for v in k))


def swept_cols(group, candidates):
    """The candidate columns that take more than one value in `group`. A column absent from
    `group`, or constant, was not swept and stays out of the combo key.
    """
    return [c for c in candidates if c in group and group[c].nunique(dropna=True) > 1]


def _pick_with_tie_break(combos, top_k, tie_tolerance):
    """Order `combos` one pick at a time: among the remaining combos whose score_iqm is within
    `tie_tolerance` (relative, e.g. 0.05 = 5%) of the best remaining score_iqm, take the one with
    the best tie_score_iqm (then score_iqm). A combo with no tie score loses the tie-break.
    """
    remaining = combos.copy()
    picks, n_tied = [], []
    while len(remaining) and len(picks) < top_k:
        best = remaining["score_iqm"].max()
        tied = remaining[remaining["score_iqm"] >= best - tie_tolerance * abs(best)]
        pick = tied.sort_values(["tie_score_iqm", "score_iqm"], ascending=False, na_position="last").index[0]
        picks.append(pick)
        n_tied.append(len(tied))
        remaining = remaining.drop(pick)
    return combos.loc[picks].assign(n_tied=n_tied)


def _rank_combos(grp, hp_cols, rank_by, top_k, tie_break_by=None, tie_tolerance=0.0):
    """Top-k hyperparameter combos of one (variant, algorithm) group, best first: ranked by the
    IQM over seeds, ties broken by the mean. With `tie_break_by`, combos within `tie_tolerance`
    of the best IQM are instead ordered by the IQM of `tie_break_by` (_pick_with_tie_break).
    """
    cols = swept_cols(grp, hp_cols)
    aggregations = dict(
        scores=(rank_by, lambda s: s.tolist()),
        score_mean=(rank_by, "mean"),
        score_std=(rank_by, "std"),
        n_seeds=("run_id", "size"),
        run_ids=("run_id", lambda s: s.tolist()),
    )
    if tie_break_by:
        aggregations["tie_scores"] = (tie_break_by, lambda s: s.dropna().tolist())
    if cols:
        combos = grp.groupby(cols, dropna=False).agg(**aggregations).reset_index()
    else:
        combos = grp.assign(_one=0).groupby("_one").agg(**aggregations).reset_index(drop=True)
    for c in hp_cols:
        if c not in combos:
            # not swept in this group: its single value (or NaN when absent) for the CSV
            combos[c] = grp[c].dropna().iloc[0] if c in grp and grp[c].notna().any() else np.nan
    bands = [iqm_band(scores) for scores in combos.pop("scores")]
    combos[["score_iqm", "score_p10", "score_p90"]] = pd.DataFrame(bands, index=combos.index)
    combos = combos.sort_values(["score_iqm", "score_mean"], ascending=False)
    if tie_break_by:
        tie_bands = [iqm_band(scores) if scores else (np.nan,) * 3 for scores in combos.pop("tie_scores")]
        combos[["tie_score_iqm", "tie_score_p10", "tie_score_p90"]] = pd.DataFrame(tie_bands, index=combos.index)
        combos = _pick_with_tie_break(combos, top_k, tie_tolerance)
    combos = combos.head(top_k).reset_index(drop=True)
    combos["rank"] = np.arange(1, len(combos) + 1)
    return combos


def select_top_k(runs_df, variant_fields, hp_cols, rank_by, top_k, tie_break_by=None, tie_tolerance=0.0):
    """One row per kept combo: the top_k hyperparameter combos (over `hp_cols`, seeds pooled)
    of each (variant_fields..., algorithm) group, ranked by the IQM over seeds of `rank_by`,
    with its 10th/90th percentile bootstrap band (score_p10/score_p90).

    With `tie_break_by` (another summary score), the combos whose IQM is within `tie_tolerance`
    (relative: 0.05 = 5%) of the best are ranked by the IQM of `tie_break_by` instead, one pick
    at a time (see _pick_with_tie_break); the TIE_COLS columns are added.

    Runs without a `rank_by` value (launched before main.py logged it) are dropped, with a
    printed count per group.
    """
    group_cols = list(variant_fields) + ["algorithm"]
    columns = group_cols + list(hp_cols) + RESULT_COLS + (TIE_COLS if tie_break_by else [])

    missing = runs_df[rank_by].isna()
    if missing.any():
        counts = runs_df[missing].groupby(group_cols, dropna=False).size()
        print(f"Warning: skipping {int(missing.sum())} run(s) without '{rank_by}' in their summary:")
        for key, n in counts.items():
            print(f"  {key}: {n}")
    scored = runs_df[~missing]

    selected = []
    for key, grp in scored.groupby(group_cols, dropna=False):
        combos = _rank_combos(grp, hp_cols, rank_by, top_k, tie_break_by, tie_tolerance)
        for col, val in zip(group_cols, key if isinstance(key, tuple) else (key,)):
            combos[col] = val
        selected.append(combos)

    if not selected:
        return pd.DataFrame(columns=columns)
    return pd.concat(selected, ignore_index=True)[columns]
