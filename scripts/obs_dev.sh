#!/usr/bin/env bash
# Observability map, development phase: fit the per-signal rules and the
# prognostic models on the training units of every subset and seed, with the
# cross-fitted validation and the nested errors, and write
# results/obs/DEVELOPMENT.md. The test units are not read.
# Requires the reference models (scripts/reference.sh, results/reference).
#
# Usage: bash scripts/obs_dev.sh [CONFIG] [JOBS] [resume]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
JOBS="${2:-$( (sysctl -n hw.ncpu 2>/dev/null) || nproc 2>/dev/null || echo 8 )}"
SKIP=""; [ "${3:-}" = "resume" ] && SKIP="--skip-existing"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p logs
LOG="logs/obsfit_$(date +%Y%m%d_%H%M%S).log"
{
    ${PYTHON} -m opctx tasks --config "${CONFIG}" | \
        xargs -P "${JOBS}" -L1 bash -c \
        "${PYTHON}"' -m opctx obsfit --config "'"${CONFIG}"'" --subset "$0" --seed "$1" '"${SKIP}"
    ${PYTHON} -m opctx obsdev --config "${CONFIG}"
    echo "[obs] done: results/obs/DEVELOPMENT.md (training units only)"
} 2>&1 | tee "${LOG}"
