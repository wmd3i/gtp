#!/usr/bin/env bash

set -euo pipefail

VARIANT=${VARIANT:-single}
case "${VARIANT}" in
  single|double)
    ;;
  *)
    echo "VARIANT must be either 'single' or 'double'." >&2
    exit 1
    ;;
esac

DATE=${DATE:-$(date +'%Y%m%d_%H%M')}
PYTHON_BIN=${PYTHON_BIN:-python}
USE_UV=${USE_UV:-1}
export MUJOCO_GL=${MUJOCO_GL:-egl}

TASK_IDS=${TASK_IDS:-"1 2 3 4 5"}
SEED_LIST=${SEED_LIST:-"0 1 2 3 4 5 6 7"}
DEVICE=${DEVICE:-0}
DATASET_BACKEND=${DATASET_BACKEND:-ogbench}
DATASET_DIR=${DATASET_DIR:-$HOME/.ogbench/data}
NUM_STEPS_PER_EPOCH=${NUM_STEPS_PER_EPOCH:-1000}
NUM_EPOCHS=${NUM_EPOCHS:-1000}
EVAL_FREQ=${EVAL_FREQ:-}
EVAL_EPISODES=${EVAL_EPISODES:-50}
BATCH_SIZE=${BATCH_SIZE:-256}
RESUME=${RESUME:-0}
SAVE_BEST_MODEL=${SAVE_BEST_MODEL:-1}
LR_DECAY=${LR_DECAY:-0}
RUN_TAG=${RUN_TAG:-gtp_cube_${VARIANT}}
EXP_SUFFIX=${EXP_SUFFIX:-}

if [ "${USE_UV}" = "1" ]; then
  RUNNER=(uv run "${PYTHON_BIN}")
else
  RUNNER=("${PYTHON_BIN}")
fi

LOG_DIR="log/${DATE}_${RUN_TAG}"
mkdir -p "${LOG_DIR}"

for task_id in ${TASK_IDS}; do
  case "${task_id}" in
    1|2|3|4|5)
      ENV_NAME="cube-${VARIANT}-play-singletask-task${task_id}-v0"
      ;;
    *)
      echo "TASK_IDS must only contain values in: 1 2 3 4 5" >&2
      exit 1
      ;;
  esac

  for seed in ${SEED_LIST}; do
    EXP_NAME="${RUN_TAG}_task${task_id}_seed${seed}"
    if [ -n "${EXP_SUFFIX}" ]; then
      EXP_NAME="${EXP_NAME}_${EXP_SUFFIX}"
    fi
    LOG_FILE="${LOG_DIR}/${ENV_NAME}_seed${seed}.log"

    CMD=(
      "${RUNNER[@]}"
      -W ignore
      -m trainers.gtp
      --env_name "${ENV_NAME}"
      --dataset_backend "${DATASET_BACKEND}"
      --dataset_dir "${DATASET_DIR}"
      --exp "${EXP_NAME}"
      --device "${DEVICE}"
      --seed "${seed}"
      --num_steps_per_epoch "${NUM_STEPS_PER_EPOCH}"
      --num_epochs "${NUM_EPOCHS}"
      --eval_episodes "${EVAL_EPISODES}"
      --batch_size "${BATCH_SIZE}"
    )

    if [ -n "${EVAL_FREQ}" ]; then
      CMD+=(--eval_freq "${EVAL_FREQ}")
    fi

    if [ "${RESUME}" = "1" ]; then
      CMD+=(--resume)
    fi

    if [ "${SAVE_BEST_MODEL}" = "1" ]; then
      CMD+=(--save_best_model)
    fi

    if [ "${LR_DECAY}" = "1" ]; then
      CMD+=(--lr_decay)
    fi

    if [ "$#" -gt 0 ]; then
      CMD+=("$@")
    fi

    echo "Running ${ENV_NAME} seed ${seed} -> ${LOG_FILE}"
    "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
  done
done
