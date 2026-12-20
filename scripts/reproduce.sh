#!/usr/bin/env bash
# Whole study: data preparation, observability map (development, then test),
# robustness analyses (development, then test), the null simulation
# of the external test, and the figures of the article. The acceptance criteria
# are those fixed in configs/study.yaml.
#
# Usage: bash scripts/reproduce.sh [CONFIG] [JOBS]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
JOBS="${2:-$( (sysctl -n hw.ncpu 2>/dev/null) || nproc 2>/dev/null || echo 8 )}"
bash scripts/prepare.sh  "${CONFIG}"
bash scripts/obs_dev.sh   "${CONFIG}" "${JOBS}"
bash scripts/obs_test.sh  "${CONFIG}" "${JOBS}"
bash scripts/rob_dev.sh   "${CONFIG}" "${JOBS}"
bash scripts/rob_test.sh  "${CONFIG}" "${JOBS}"
bash scripts/calibration.sh "${CONFIG}" "${JOBS}"
"${PYTHON:-python}" scripts/figures.py --config "${CONFIG}"
# Fixed illustration for the paper examples.
"${PYTHON:-python}" scripts/fig_dilution.py --output results/figures/fig-dilution.pdf
