#!/usr/bin/env bash
# Local, asynchronous, parallel batch runner for a sweep JSON config, run from the repo root
# in the Python environment where requirements.txt is installed:
#   MAX_PARALLEL=8 bash experiments/runner/run_batch.sh [--force] experiments/runner/configs/CartPole.json
set -euo pipefail

# main.py caps torch to 1 thread/process, so runs are single-core-bound rather than
# each fighting over a ~20-thread BLAS pool — headroom for far more concurrent runs.
MAX_PARALLEL="${MAX_PARALLEL:-2}"

FORCE=0
CONFIG=""
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        *) CONFIG="$arg" ;;
    esac
done
CONFIG="${CONFIG:-experiments/runner/configs/CartPole.json}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs/${TIMESTAMP}"
mkdir -p "$LOG_DIR"

LIST_ARGS=(--config "$CONFIG" --list)
(( FORCE )) && LIST_ARGS+=(--force)
# Capture the list command's own exit code directly rather than relying on mapfile's status
# via process substitution -- a failing `python ... --list` that writes nothing to stdout
# (e.g. the wandb fetch for the skip-existing check errors out) does NOT make `mapfile`
# itself report failure, so that alone would silently proceed with an empty RUN_NAMES.
LIST_OUTPUT="$(mktemp)"
trap 'rm -f "$LIST_OUTPUT"' EXIT
if ! python experiments/runner/run_experiment.py "${LIST_ARGS[@]}" > "$LIST_OUTPUT"; then
    echo "Failed to list/expand experiments (see error above)." >&2
    exit 1
fi
mapfile -t RUN_NAMES < "$LIST_OUTPUT"

echo "Skip-existing: $([[ $FORCE -eq 1 ]] && echo 'disabled (--force)' || echo enabled)"
echo "Launching ${#RUN_NAMES[@]} run(s) from ${CONFIG}, up to ${MAX_PARALLEL} in parallel."
echo "Logs: ${LOG_DIR}/"

declare -A PID_TO_NAME
FAILED_RUNS=()

active_jobs() {
    jobs -rp | wc -l
}

for run_name in "${RUN_NAMES[@]}"; do
    if (( $(active_jobs) >= MAX_PARALLEL )); then
        wait -n
    fi

    python experiments/runner/run_experiment.py --config "$CONFIG" --name "$run_name" \
        > "${LOG_DIR}/${run_name}.log" 2>&1 &
    PID_TO_NAME["$!"]="$run_name"

    echo "Started ${run_name} (pid $!)"
done

for pid in "${!PID_TO_NAME[@]}"; do
    if ! wait "$pid"; then
        FAILED_RUNS+=("${PID_TO_NAME[$pid]}")
    fi
done

echo ""
echo "==== Batch summary ===="
echo "Total: ${#RUN_NAMES[@]}   Failed: ${#FAILED_RUNS[@]}"
if (( ${#FAILED_RUNS[@]} > 0 )); then
    echo "Failed runs:"
    for name in "${FAILED_RUNS[@]}"; do
        echo "  - ${name} (see ${LOG_DIR}/${name}.log)"
    done
    exit 1
fi

echo "All runs completed successfully."
