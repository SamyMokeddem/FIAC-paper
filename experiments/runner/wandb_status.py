import os

import wandb

# wandb entity of the runs to check; unset = your wandb default entity (as main.py's --wandb_entity)
ENTITY = os.environ.get("WANDB_ENTITY")
DEFAULT_PROJECT = "FIAC"  # keep in sync with main.py's wandb_project default


def entity_project(project):
    return f"{ENTITY}/{project}" if ENTITY else project

# (params key, wandb config key, resolver, missing-key default) -- resolver(params)
# reproduces main.py's own fallback so a params dict that omits a key (relying on main.py's
# default) still compares equal to a wandb run that logged the resolved value. The fourth
# element is what a *wandb config* lacking this key entirely means -- i.e. the run predates
# this field being added to wandb.init(config=...) and therefore ran with main.py's
# then-current default for it (which, since this field didn't exist yet, was always the
# same as the field's default is today). Defaults mirror main.py's run() signature -- keep
# these in sync if that signature changes.
COMPARE_FIELDS = [
    ("algo",            "algorithm",        lambda p: p["algo"],                       None),
    ("env_name",        "env",              lambda p: p["env_name"],                   None),
    ("batch_size",       "batch_size",       lambda p: p.get("batch_size", 256),        256),
    ("hidden_dim",        "hidden_dim",       lambda p: p.get("hidden_dim", 256),        256),
    ("lr",                 "lr",               lambda p: p.get("lr", 1e-4),               1e-4),
    ("lr_actor",            "lr_actor",         lambda p: p.get("lr_actor", p.get("lr", 1e-4)), 1e-4),
    ("lr_critic",            "lr_critic",        lambda p: p.get("lr_critic", p.get("lr", 1e-4)), 1e-4),
    ("total_timesteps",       "total_timesteps",  lambda p: p.get("total_timesteps", 1e6),   1e6),
    ("rollout_length",         "rollout_length",   lambda p: p.get("rollout_length", 128),    128),
    ("seed",                   "seed",             lambda p: p.get("seed", None),             None),
    ("env_kwargs",               "env_kwargs",       lambda p: p.get("env_kwargs", {}),         {}),
    ("embedding_dim",             "embedding_dim",    lambda p: p.get("embedding_dim", 128),     128),
    ("entropy_coef",               "entropy_coef",     lambda p: p.get("entropy_coef", 0.0),      0.0),
    ("future_window_k_state",       "future_window_k_state", lambda p: p.get("future_window_k_state", p.get("future_window_k", 0)), 0),
    ("future_window_k_action",      "future_window_k_action", lambda p: p.get("future_window_k_action", p.get("future_window_k", 0)), 0),
    ("future_window_k_reward",      "future_window_k_reward", lambda p: p.get("future_window_k_reward", p.get("future_window_k", 0)), 0),
    ("lambda_coef",                   "lambda_coef",      lambda p: p.get("lambda_coef", 0.0),       0.0),
    ("lambda_actor",                  "lambda_actor",     lambda p: p.get("lambda_actor", None),     None),
    ("gamma",                         "gamma",            lambda p: p.get("gamma", 0.99),            0.99),
]


def fetch_finished_run_configs(runs=None, entity_project=DEFAULT_PROJECT):
    """Finished wandb runs' config dicts, optionally pre-filtered to params shared by `runs`.

    lazy=False pulls config into the same paginated query as name/state (the RUN_FRAGMENT,
    not LIGHTWEIGHT_RUN_FRAGMENT) -- with the default lazy=True, run.config isn't in that
    initial page at all, so accessing it per run triggers a separate slow GraphQL round-trip
    for each one.
    """
    api = wandb.Api()
    filters = _common_filter(runs) if runs else {"state": "finished"}
    runs_result = api.runs(entity_project, filters=filters, lazy=False)
    return [run.config for run in runs_result if run.state == "finished"]


def _values_match(a, b):
    if isinstance(a, dict) or isinstance(b, dict):
        return (a or {}) == (b or {})
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def _common_filter(runs):
    """wandb API `filters` dict for COMPARE_FIELDS values shared by every run in `runs`.

    Only fields where every expanded run resolves to the same value are included -- this
    narrows the server-side query without changing which runs count as "already finished";
    the exact match in params_already_finished still re-checks everything client-side. Dict-
    valued fields (e.g. env_kwargs) are flattened into one config.<key>.<subkey> filter clause
    per inner key rather than filtered on the dict as a whole -- since we only do this when the
    dict is identical across every run, there's no key-ordering/null-vs-missing ambiguity left
    for wandb's server-side query to get wrong.
    """
    if not runs:
        return {}

    all_params = list(runs.values())
    common = {"state": "finished"}
    for params_key, wandb_key, fn, missing_default in COMPARE_FIELDS:
        resolved_values = [fn(p) for p in all_params]
        first = resolved_values[0]
        if first is None:
            continue  # unreliable to filter server-side (null-vs-missing semantics) --
                       # leave these to the exact client-side check instead
        if _values_match(first, missing_default):
            continue  # a run predating this field lacks the key entirely yet still matches
                       # client-side (missing means default) -- a server-side equality filter
                       # would drop it
        if not all(_values_match(first, v) for v in resolved_values[1:]):
            continue  # varies across runs -- not safe to pre-filter on
        if isinstance(first, dict):
            for subkey, subval in first.items():
                common[f"config.{wandb_key}.{subkey}"] = subval
        else:
            common[f"config.{wandb_key}"] = first
    return common


def params_already_finished(params, finished_configs):
    resolved = {params_key: fn(params) for params_key, _, fn, _ in COMPARE_FIELDS}
    for config in finished_configs:
        if all(
            _values_match(resolved[params_key], config.get(wandb_key, missing_default))
            for params_key, wandb_key, fn, missing_default in COMPARE_FIELDS
        ):
            return True
    return False


def filter_unfinished(runs, finished_configs):
    """runs: {run_name: params} as returned by run_experiment.expand_experiments()."""
    return {
        name: params for name, params in runs.items()
        if not params_already_finished(params, finished_configs)
    }
