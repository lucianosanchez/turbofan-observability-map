#!/usr/bin/env bash
# Data preparation and reference models: derive the observation tables from the
# public files (data_source/), then fit the reference models ("clock" and
# "normalized") on the training units of every subset and seed, with their
# nested cross-validated errors (results/reference). The test units are not read.
#
# Usage: bash scripts/reference.sh [CONFIG] [JOBS] [resume]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
JOBS="${2:-$( (sysctl -n hw.ncpu 2>/dev/null) || nproc 2>/dev/null || echo 8 )}"
SKIP=""; [ "${3:-}" = "resume" ] && SKIP="--skip-existing"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p logs
LOG="logs/reference_$(date +%Y%m%d_%H%M%S).log"
{
    ${PYTHON} -m opctx prepare --config "${CONFIG}"
    ${PYTHON} -m opctx tasks --config "${CONFIG}" | \
        xargs -P "${JOBS}" -L1 bash -c \
        "${PYTHON}"' -m opctx reference --config "'"${CONFIG}"'" --subset "$0" --seed "$1" '"${SKIP}"
    echo "[reference] done: results/reference/"
} 2>&1 | tee "${LOG}"
