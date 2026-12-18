#!/usr/bin/env bash
# Robustness analyses, test: evaluate the real-noise experiments, the direct trees,
# the corrected maps, other shapes of D and the convolutional network on the test
# units, and apply the criteria of configs/study.yaml (robustness): results/rob/TEST.md.
# Run it only after those criteria are fixed. Requires results/obs/fits.
#
# Usage: bash scripts/rob_test.sh [CONFIG] [JOBS]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
JOBS="${2:-$( (sysctl -n hw.ncpu 2>/dev/null) || nproc 2>/dev/null || echo 8 )}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p logs
LOG="logs/robeval_$(date +%Y%m%d_%H%M%S).log"
{
    ${PYTHON} -m opctx robtasks --config "${CONFIG}" | \
        xargs -P "${JOBS}" -L1 bash -c \
        "${PYTHON}"' -m opctx robeval --config "'"${CONFIG}"'" --subset "$0" --seed "$1"'
    ${PYTHON} -m opctx robtest --config "${CONFIG}"
    echo "[rob] done: results/rob/TEST.md"
} 2>&1 | tee "${LOG}"
