#!/usr/bin/env bash

set -euo pipefail

ENV_NAME=${ENV_NAME:-kitchen-complete-v0}
EXP_NAME=${EXP_NAME:-gtp_kitchen_demo}
SEED=${SEED:-1}
DEVICE=${DEVICE:-0}
PYTHON_BIN=${PYTHON_BIN:-python}
USE_UV=${USE_UV:-1}
DATE=${DATE:-$(date +'%Y%m%d_%H%M%S')}
LOG_DIR=${LOG_DIR:-log/examples}
LOG_FILE="${LOG_DIR}/${DATE}_${EXP_NAME}.log"
mkdir -p "${LOG_DIR}"

if [ "${USE_UV}" = "1" ]; then
  RUNNER=(uv run "${PYTHON_BIN}")
else
  RUNNER=("${PYTHON_BIN}")
fi

CMD=(
  "${RUNNER[@]}"
  -W ignore
  -m trainers.gtp
  --env_name "${ENV_NAME}"
  --exp "${EXP_NAME}"
  --device "${DEVICE}"
  --seed "${SEED}"
  --save_best_model
  --num_steps_per_epoch 100
  --lr_decay
)

if [ "$#" -gt 0 ]; then
  CMD+=("$@")
fi

echo "Running ${ENV_NAME} seed ${SEED} -> ${LOG_FILE}"
"${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
