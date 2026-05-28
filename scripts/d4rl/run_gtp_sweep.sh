#!/usr/bin/env bash

set -euo pipefail

if [ -n "${ENVS:-}" ]; then
  read -r -a envs <<< "${ENVS}"
else
  envs=(
    halfcheetah-medium-v2
    hopper-medium-v2
    walker2d-medium-v2
    halfcheetah-medium-replay-v2
    hopper-medium-replay-v2
    walker2d-medium-replay-v2
    halfcheetah-medium-expert-v2
    hopper-medium-expert-v2
    walker2d-medium-expert-v2
    antmaze-umaze-v0
    antmaze-umaze-diverse-v0
    antmaze-medium-play-v0
    antmaze-medium-diverse-v0
    antmaze-large-play-v0
    antmaze-large-diverse-v0
    pen-human-v1
    pen-cloned-v1
    kitchen-complete-v0
    kitchen-partial-v0
    kitchen-mixed-v0
  )
fi

if [ -n "${SEED_LIST:-}" ]; then
  read -r -a seeds <<< "${SEED_LIST}"
else
  seeds=(1 2 3 4 5)
fi

DATE=${DATE:-$(date +'%Y%m%d_%H%M')}
PYTHON_BIN=${PYTHON_BIN:-python}
USE_UV=${USE_UV:-1}
DEVICE=${DEVICE:-0}
MAX_PARALLEL=${MAX_PARALLEL:-5}
EXP_PREFIX=${EXP_PREFIX:-gtp}
SAVE_BEST_MODEL=${SAVE_BEST_MODEL:-1}
LR_DECAY=${LR_DECAY:-1}

if [ "${USE_UV}" = "1" ]; then
  RUNNER=(uv run "${PYTHON_BIN}")
else
  RUNNER=("${PYTHON_BIN}")
fi

LOG_DIR="log/${DATE}_${EXP_PREFIX}_d4rl"
mkdir -p "${LOG_DIR}"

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
  local env_name="$1"
  local seed="$2"
  local exp_name="${EXP_PREFIX}_seed${seed}"
  local log_file="${LOG_DIR}/${env_name}_${EXP_PREFIX}_seed${seed}.log"

  echo "Running ${env_name} seed ${seed} -> ${log_file}"
  (
    set -o pipefail
    CMD=(
      "${RUNNER[@]}"
      -W ignore
      -m trainers.gtp
      --env_name "${env_name}"
      --exp "${exp_name}"
      --device "${DEVICE}"
      --seed "${seed}"
    )

    if [ "${SAVE_BEST_MODEL}" = "1" ]; then
      CMD+=(--save_best_model)
    fi

    if [ "${LR_DECAY}" = "1" ]; then
      CMD+=(--lr_decay)
    fi

    if [ "$#" -gt 2 ]; then
      CMD+=("${@:3}")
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
for env_name in "${envs[@]}"; do
  for seed in "${seeds[@]}"; do
    run_one "${env_name}" "${seed}" "$@"
    ((active_jobs += 1))

    if ((active_jobs >= MAX_PARALLEL)); then
      wait_for_next
      ((active_jobs -= 1))
    fi
  done
done

while ((active_jobs > 0)); do
  wait_for_next
  ((active_jobs -= 1))
done

echo "All jobs finished successfully."
