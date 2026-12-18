#!/usr/bin/env bash
# Robustness analyses, development: real-noise experiments, direct varying-coefficient
# trees, corrected parameters and the convolutional network on the training units,
# with cross-fitted tests and nested errors; writes results/rob/DEVELOPMENT.md.
# The test units are not read.
#
# Usage: bash scripts/rob_dev.sh [CONFIG] [JOBS] [resume]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
JOBS="${2:-$( (sysctl -n hw.ncpu 2>/dev/null) || nproc 2>/dev/null || echo 8 )}"
SKIP=""; [ "${3:-}" = "resume" ] && SKIP="--skip-existing"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p logs
LOG="logs/robfit_$(date +%Y%m%d_%H%M%S).log"
{
    ${PYTHON} -m opctx robtasks --config "${CONFIG}" | \
        xargs -P "${JOBS}" -L1 bash -c \
        "${PYTHON}"' -m opctx robfit --config "'"${CONFIG}"'" --subset "$0" --seed "$1" '"${SKIP}"
    ${PYTHON} -m opctx robdev --config "${CONFIG}"
    echo "[rob] done: results/rob/DEVELOPMENT.md (training units only)"
} 2>&1 | tee "${LOG}"
