#!/usr/bin/env bash

set -euo pipefail

VARIANT=${VARIANT:-single}
case "${VARIANT}" in
  single)
    DEFAULT_FLOW_ALPHA=300
    ;;
  double)
    DEFAULT_FLOW_ALPHA=100
    ;;
  *)
    echo "VARIANT must be either 'single' or 'double'." >&2
    exit 1
    ;;
esac

TRAINER=${TRAINER:-gtp}
TASK_IDS=${TASK_IDS:-"1"}
SEED_LIST=${SEED_LIST:-"0"}
DATE=${DATE:-$(date +'%Y%m%d_%H%M')}
EXP_SUFFIX=${EXP_SUFFIX:-}
PYTHON_BIN=${PYTHON_BIN:-python}
USE_UV=${USE_UV:-1}
export MUJOCO_GL=${MUJOCO_GL:-egl}
DEVICE=${DEVICE:-0}
DATASET_BACKEND=${DATASET_BACKEND:-ogbench}
DATASET_DIR=${DATASET_DIR:-$HOME/.ogbench/data}
NUM_STEPS_PER_EPOCH=${NUM_STEPS_PER_EPOCH:-1000}
EVAL_FREQ=${EVAL_FREQ:-100}
EVAL_EPISODES=${EVAL_EPISODES:-50}
BATCH_SIZE=${BATCH_SIZE:-256}
RESUME=${RESUME:-0}
SAVE_BEST_MODEL=${SAVE_BEST_MODEL:-1}

case "${TRAINER}" in
  gtp)
    TRAINER_MODULE="trainers.gtp"
    RUN_TAG=${RUN_TAG:-gtp_visual_cube_${VARIANT}}
    DEFAULT_NUM_EPOCHS=1000
    DEFAULT_LR_DECAY=1
    ;;
  flow_ql)
    TRAINER_MODULE="trainers.flow_ql"
    RUN_TAG=${RUN_TAG:-flowql_visual_cube_${VARIANT}}
    DEFAULT_NUM_EPOCHS=500
    DEFAULT_LR_DECAY=0
    ALPHA=${ALPHA:-${DEFAULT_FLOW_ALPHA}}
    ETA=${ETA:-1.0}
    T=${T:-10}
    ENCODER=${ENCODER:-impala_small}
    FRAME_STACK=${FRAME_STACK:-3}
    P_AUG=${P_AUG:-0.5}
    ACTION_CLIP_EPS=${ACTION_CLIP_EPS:-1e-5}
    ;;
  *)
    echo "Unsupported TRAINER: ${TRAINER}. Use gtp or flow_ql." >&2
    exit 1
    ;;
esac

NUM_EPOCHS=${NUM_EPOCHS:-${DEFAULT_NUM_EPOCHS}}
LR_DECAY=${LR_DECAY:-${DEFAULT_LR_DECAY}}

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
      ENV_NAME="visual-cube-${VARIANT}-play-singletask-task${task_id}-v0"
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
      -m "${TRAINER_MODULE}"
      --env_name "${ENV_NAME}"
      --dataset_backend "${DATASET_BACKEND}"
      --dataset_dir "${DATASET_DIR}"
      --exp "${EXP_NAME}"
      --device "${DEVICE}"
      --seed "${seed}"
      --num_steps_per_epoch "${NUM_STEPS_PER_EPOCH}"
      --num_epochs "${NUM_EPOCHS}"
      --eval_freq "${EVAL_FREQ}"
      --eval_episodes "${EVAL_EPISODES}"
      --batch_size "${BATCH_SIZE}"
    )

    if [ "${RESUME}" = "1" ]; then
      CMD+=(--resume)
    fi

    if [ "${SAVE_BEST_MODEL}" = "1" ]; then
      CMD+=(--save_best_model)
    fi

    if [ "${LR_DECAY}" = "1" ]; then
      CMD+=(--lr_decay)
    fi

    if [ "${TRAINER}" = "gtp" ] && [ -n "${ETA:-}" ]; then
      CMD+=(--eta "${ETA}")
    fi

    if [ "${TRAINER}" = "flow_ql" ]; then
      CMD+=(
        --alpha "${ALPHA}"
        --eta "${ETA}"
        --T "${T}"
        --encoder "${ENCODER}"
        --frame_stack "${FRAME_STACK}"
        --p_aug "${P_AUG}"
        --action_clip_eps "${ACTION_CLIP_EPS}"
      )
    fi

    if [ "$#" -gt 0 ]; then
      CMD+=("$@")
    fi

    echo "Running ${ENV_NAME} seed ${seed} -> ${LOG_FILE}"
    "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
  done
done
