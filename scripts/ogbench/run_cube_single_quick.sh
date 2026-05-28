#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export VARIANT="${VARIANT:-single}"
export RUN_TAG="${RUN_TAG:-gtp_cube_single_quick}"
export SEED_LIST="${SEED_LIST:-${SEED:-1}}"
export NUM_EPOCHS="${NUM_EPOCHS:-500}"
export EVAL_EPISODES="${EVAL_EPISODES:-20}"
export LR_DECAY="${LR_DECAY:-1}"

exec "${SCRIPT_DIR}/run_cube_tasks.sh" "$@"
