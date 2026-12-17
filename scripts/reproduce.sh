#!/usr/bin/env bash
# Whole study, in the order in which it was run: data preparation and reference
# models, observability map (development, then test) and robustness phase
# (development, then test), and the figures of the article. The acceptance
# criteria of the test phases are those already fixed in configs/study.yaml.
#
# Usage: bash scripts/reproduce.sh [CONFIG] [JOBS]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
JOBS="${2:-$( (sysctl -n hw.ncpu 2>/dev/null) || nproc 2>/dev/null || echo 8 )}"
bash scripts/reference.sh "${CONFIG}" "${JOBS}"
bash scripts/obs_dev.sh   "${CONFIG}" "${JOBS}"
bash scripts/obs_test.sh  "${CONFIG}" "${JOBS}"
bash scripts/rob_dev.sh   "${CONFIG}" "${JOBS}"
bash scripts/rob_test.sh  "${CONFIG}" "${JOBS}"
"${PYTHON:-python}" scripts/figures.py --config "${CONFIG}"
