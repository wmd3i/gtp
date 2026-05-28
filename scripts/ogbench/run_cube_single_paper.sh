#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export VARIANT="${VARIANT:-single}"
export RUN_TAG="${RUN_TAG:-gtp_cube_single_paper}"
export EVAL_FREQ="${EVAL_FREQ:-100}"

exec "${SCRIPT_DIR}/run_cube_tasks.sh" "$@"
