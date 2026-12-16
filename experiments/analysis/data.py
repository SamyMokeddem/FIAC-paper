"""wandb access: the run list (config + end-of-run summary, one paginated query) and the
per-run history cache. Histories are only fetched for the runs selection.py keeps.
"""
import json
import os
import re

import pandas as pd
import tqdm
import wandb
from wandb_gql import gql

# Local pickle cache for run.history(), keyed by run_id, no expiry: only "finished" runs are
# fetched, so a cached history never changes afterwards.
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "history")


def build_wandb_filters(filters_cfg):
    """wandb `filters` dict for api.runs(), from an analysis config's "filters" section."""
    filters = {"state": "finished"}
    conditions = list(filters_cfg.get("extra_conditions", []))
    if filters_cfg.get("algorithm"):
        conditions.append({"config.algorithm": {"$in": filters_cfg["algorithm"]}})
    if filters_cfg.get("env"):
        conditions.append({"config.env": {"$in": filters_cfg["env"]}})
    if filters_cfg.get("name"):
        conditions.append({"$or": [
            {"displayName": {"$regex": f"^{re.escape(n)}_"}} for n in filters_cfg["name"]
        ]})
    if conditions:
        filters["$and"] = conditions
    return filters


def k_combo_label(row):
    """LaTeX label for a run's future-window combo, e.g. "$z=(s_{t:20}, a_{t:20})$": one term
    per nonzero future_window_k_{state,action,reward}. All zero -> "$z=\\varnothing$".
    """
    terms = []
    for key, symbol in (("future_window_k_state", "s"), ("future_window_k_action", "a"),
                        ("future_window_k_reward", "r")):
        k = row.get(key)
        if pd.notna(k) and k != 0:
            terms.append(f"{symbol}_{{t:{int(k)}}}")
    if not terms:
        return r"$z=\varnothing$"
    return "$z=(" + ", ".join(terms) + ")$"


# Only the fields the analysis needs. api.runs(lazy=False) also pulls every run's
# systemMetrics, historyKeys and full summary, ~100x slower (7 vs 800 runs/s on FIAC-RNN);
# summaryMetrics(keys:) has the server trim the summary to the ranking key(s).
RUNS_QUERY = gql("""
query Runs($project: String!, $entity: String!, $cursor: String, $perPage: Int,
           $filters: JSONString, $keys: [String!]) {
  project(name: $project, entityName: $entity) {
    runCount(filters: $filters)
    runs(filters: $filters, after: $cursor, first: $perPage, order: "+created_at") {
      edges { node { name displayName config summaryMetrics(keys: $keys) } }
      pageInfo { hasNextPage endCursor }
    }
  }
}""")


def _unwrap_config(config):
    """Raw run config JSON -> {key: value}, without wandb's {"value": ..., "desc": ...}
    wrapping when present, and without internal "_wandb"-style keys.
    """
    unwrapped = {}
    for key, value in config.items():
        if key.startswith("_"):
            continue
        if isinstance(value, dict) and "value" in value and set(value) <= {"value", "desc"}:
            value = value["value"]
        unwrapped[key] = value
    return unwrapped


def fetch_runs(project, filters_cfg, summary_keys, per_page=500):
    """Finished runs matching `filters_cfg`, as a DataFrame.

    One row per run: every config field, every env_kwargs field flattened to its bare name
    (map_name, noise_std, ...), and the value of each summary key in `summary_keys` (one key or
    a list; NaN when the run never logged it). No history is downloaded here.
    """
    summary_keys = [summary_keys] if isinstance(summary_keys, str) else list(summary_keys)
    api = wandb.Api(timeout=120)
    # "entity/project", or a bare "project" under your wandb default entity
    entity, project_name = project.split("/") if "/" in project else (api.default_entity, project)
    variables = dict(entity=entity, project=project_name, perPage=per_page,
                     filters=json.dumps(build_wandb_filters(filters_cfg)), keys=summary_keys)

    rows = []
    cursor = None
    progress = None
    while True:
        result = api.client.execute(RUNS_QUERY, variable_values={**variables, "cursor": cursor})["project"]
        if progress is None:
            progress = tqdm.tqdm(total=result["runCount"], desc="Fetching runs")
        for edge in result["runs"]["edges"]:
            node = edge["node"]
            config = _unwrap_config(json.loads(node["config"] or "{}"))
            env_kwargs = config.pop("env_kwargs", None) or {}
            summary = json.loads(node["summaryMetrics"] or "{}")
            # GraphQL "name" is the run id used in paths; the display name is "displayName"
            rows.append({"run_id": node["name"], "name": node["displayName"], **env_kwargs, **config,
                         **{key: summary.get(key) for key in summary_keys}})
        progress.update(len(result["runs"]["edges"]))
        if not result["runs"]["pageInfo"]["hasNextPage"]:
            break
        cursor = result["runs"]["pageInfo"]["endCursor"]
    progress.close()

    runs_df = pd.DataFrame(rows)
    if runs_df.empty:
        return runs_df

    # wandb may hand back NaN as a string, and a missing key as None: both become NaN
    for key in summary_keys:
        runs_df[key] = pd.to_numeric(runs_df[key], errors="coerce")
    # sweep = base entry name, before the "_key=value" suffixes run_experiment.py appends
    runs_df["sweep"] = runs_df["name"].str.split("_").str[0]
    runs_df["k_combo"] = runs_df.apply(k_combo_label, axis=1)
    return runs_df


def fetch_histories(project, run_ids):
    """dict[run_id -> history DataFrame], read from the pickle cache (no pyarrow needed) or fetched and cached.
    Also returns how many were downloaded.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    api = wandb.Api(timeout=120)
    histories = {}
    n_downloaded = 0
    for run_id in tqdm.tqdm(run_ids, desc="Fetching histories"):
        path = os.path.join(CACHE_DIR, f"{run_id}.pkl")
        if os.path.exists(path):
            histories[run_id] = pd.read_pickle(path)
        else:
            hist = api.run(f"{project}/{run_id}").history()
            hist.to_pickle(path)
            histories[run_id] = hist
            n_downloaded += 1
    return histories, n_downloaded
