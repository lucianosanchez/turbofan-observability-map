#!/usr/bin/env bash
# Observability map, test phase: validate the rules and apply the prognostic
# models on the test units, then apply the acceptance criteria of
# configs/study.yaml (observability) and write results/obs/TEST.md.
# Run it only after those criteria are fixed.
#
# Usage: bash scripts/obs_test.sh [CONFIG] [JOBS]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
JOBS="${2:-$( (sysctl -n hw.ncpu 2>/dev/null) || nproc 2>/dev/null || echo 8 )}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p logs
LOG="logs/obseval_$(date +%Y%m%d_%H%M%S).log"
{
    ${PYTHON} -m opctx tasks --config "${CONFIG}" | \
        xargs -P "${JOBS}" -L1 bash -c \
        "${PYTHON}"' -m opctx obseval --config "'"${CONFIG}"'" --subset "$0" --seed "$1"'
    ${PYTHON} -m opctx obstest --config "${CONFIG}"
    echo "[obs] done: results/obs/TEST.md"
} 2>&1 | tee "${LOG}"
