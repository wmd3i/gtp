#!/usr/bin/env bash

set -euo pipefail

ENV_NAME=${ENV_NAME:-walker2d-medium-expert-v2}
SEED_START=${SEED_START:-1}
SEED_END=${SEED_END:-5}
DEVICE=${DEVICE:-0}
EXP_PREFIX=${EXP_PREFIX:-flowql}
MAX_PARALLEL=${MAX_PARALLEL:-5}
PYTHON_BIN=${PYTHON_BIN:-python}
USE_UV=${USE_UV:-1}

DATE=${DATE:-$(date +'%Y%m%d_%H%M%S')}
LOG_DIR="log/${DATE}_${EXP_PREFIX}_${ENV_NAME}"
mkdir -p "${LOG_DIR}"

if [ "${USE_UV}" = "1" ]; then
  RUNNER=(uv run "${PYTHON_BIN}")
else
  RUNNER=("${PYTHON_BIN}")
fi

cleanup() {
  local pid
  echo "Stopping running jobs..."
  for pid in $(jobs -pr); do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap 'cleanup; exit 130' INT TERM

run_one() {
  local seed="$1"
  local exp_name="${EXP_PREFIX}_seed${seed}"
  local log_file="${LOG_DIR}/${exp_name}.log"

  echo "Running ${ENV_NAME} seed ${seed} -> ${log_file}"
  (
    set -o pipefail
    CMD=(
      "${RUNNER[@]}"
      -W ignore
      -m trainers.flow_ql
      --env_name "${ENV_NAME}"
      --exp "${exp_name}"
      --seed "${seed}"
      --device "${DEVICE}"
    )

    if [ "$#" -gt 1 ]; then
      CMD+=("${@:2}")
    fi

    "${CMD[@]}" 2>&1 | tee "${log_file}"
  ) &
}

wait_for_next() {
  if ! wait -n; then
    echo "A job failed. Stopping remaining jobs..." >&2
    cleanup
    exit 1
  fi
}

active_jobs=0
for ((seed = SEED_START; seed <= SEED_END; seed++)); do
  run_one "${seed}" "$@"
  ((active_jobs += 1))

  if ((active_jobs >= MAX_PARALLEL)); then
    wait_for_next
    ((active_jobs -= 1))
  fi
done

while ((active_jobs > 0)); do
  wait_for_next
  ((active_jobs -= 1))
done

echo "All jobs finished successfully."
