#!/usr/bin/env bash
# Null simulation of the external permutation test (opctx/calibration.py):
# the two-stage rules of the first seed are kept fixed, every signal of the test
# units is replaced by a common slope times D plus noise, and the external test is
# repeated in every simulated fleet. Writes results/calibration/REPORT.md.
# Requires results/obs/fits (scripts/obs_dev.sh) and, for the comparison with the
# observed p-values, results/obs/test (scripts/obs_test.sh).
#
# Usage: bash scripts/calibration.sh [CONFIG] [JOBS]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
JOBS="${2:-$( (sysctl -n hw.ncpu 2>/dev/null) || nproc 2>/dev/null || echo 8 )}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p logs
LOG="logs/calibration_$(date +%Y%m%d_%H%M%S).log"
{
    ${PYTHON} -m opctx caltasks --config "${CONFIG}" | \
        xargs -P "${JOBS}" -L1 bash -c \
        "${PYTHON}"' -m opctx calfit --config "'"${CONFIG}"'" --subset "$0"'
    ${PYTHON} -m opctx caltest --config "${CONFIG}"
    echo "[calibration] done: results/calibration/REPORT.md"
} 2>&1 | tee "${LOG}"
