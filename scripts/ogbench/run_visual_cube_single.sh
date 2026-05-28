#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export VARIANT="${VARIANT:-single}"

exec "${SCRIPT_DIR}/run_visual_cube.sh" "$@"
