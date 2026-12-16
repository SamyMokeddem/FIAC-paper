import argparse
import itertools
import json
import os
import sys

MAIN_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "main.py")

def expand_experiments(config):
    defaults = config["defaults"]
    runs = {}
    for entry in config["experiments"]:
        base_name = entry["name"]
        entry_fields = {k: v for k, v in entry.items() if k != "name"}
        # env_kwargs is a dict of env-constructor kwargs, not a flat scalar -- a plain
        # {**defaults, **entry_fields} spread would replace defaults' env_kwargs wholesale
        # rather than merging it, silently dropping any key the entry doesn't repeat (e.g. a
        # shared noise_std). Deep-merge it here instead, but only when both sides are dicts --
        # env_kwargs can also be a list of whole replacement dicts (a sweep dimension, see
        # configs/example.json), which must keep overriding defaults wholesale, not merge.
        if isinstance(defaults.get("env_kwargs"), dict) and isinstance(entry_fields.get("env_kwargs"), dict):
            entry_fields["env_kwargs"] = {**defaults["env_kwargs"], **entry_fields["env_kwargs"]}
        merged = {**defaults, **entry_fields}

        sweep_keys = sorted(k for k, v in merged.items() if isinstance(v, list))
        scalar_items = {k: v for k, v in merged.items() if k not in sweep_keys}

        if not sweep_keys:
            combinations = [{}]
        else:
            value_lists = [merged[k] for k in sweep_keys]
            combinations = [dict(zip(sweep_keys, combo)) for combo in itertools.product(*value_lists)]

        for combo in combinations:
            params = {**scalar_items, **combo}
            suffix = "".join(f"_{k}={str(combo[k])}" for k in sorted(combo))
            run_name = base_name + suffix

            if run_name in runs:
                raise ValueError(f"Duplicate run name produced by expansion: '{run_name}'")
            runs[run_name] = params

    return runs


def _format_cli_value(value):
    # env_kwargs is a dict of env-constructor kwargs, not a flat scalar - encode it as a
    # single JSON-string CLI token rather than str()-ing the dict itself
    if isinstance(value, dict):
        return json.dumps(value)
    # JSON scientific notation (e.g. 1e6) parses to a Python float; format whole-number
    # floats as int strings so they still parse for CLI flags typed as int (e.g. total_timesteps)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def params_to_cli_args(params):
    args = []
    for key, value in params.items():
        args.append(f"--{key}")
        args.append(_format_cli_value(value))
    return args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--list", action="store_true", help="Print all expanded run names, one per line")
    parser.add_argument("--name", type=str, default=None, help="Run this specific expanded experiment")
    parser.add_argument("--force", action="store_true",
                         help="Skip the wandb already-finished check; list/run everything")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    runs = expand_experiments(config)

    if args.list:
        # nothing to check against when wandb logging is off
        if not args.force and os.environ.get("WANDB_MODE") not in ("disabled", "offline"):
            import wandb_status
            # each run is only checked against the wandb project it would log to
            by_project = {}
            for name, params in runs.items():
                project = params.get("wandb_project", wandb_status.DEFAULT_PROJECT)
                by_project.setdefault(project, {})[name] = params
            unfinished = {}
            for project, project_runs in by_project.items():
                try:
                    finished_configs = wandb_status.fetch_finished_run_configs(
                        project_runs, entity_project=wandb_status.entity_project(project))
                except Exception as e:
                    print(f"ERROR: failed to fetch wandb run history for skip-existing check: {e}\n"
                          "Run with --force to bypass this check.", file=sys.stderr)
                    sys.exit(1)
                unfinished.update(wandb_status.filter_unfinished(project_runs, finished_configs))
            runs = {name: params for name, params in runs.items() if name in unfinished}
        for run_name in runs:
            print(run_name)
        return

    if args.name is None:
        parser.error("either --list or --name is required")

    if args.name not in runs:
        sys.exit(f"Unknown run name '{args.name}' (not produced by expanding {args.config})")

    params = runs[args.name]
    cli_args = params_to_cli_args(params) + ["--run_name", args.name]
    os.execvp(sys.executable, [sys.executable, MAIN_PY] + cli_args)


if __name__ == "__main__":
    main()
