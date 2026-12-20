#!/usr/bin/env bash
# Data preparation: derive the observation tables from the public files
# (data_source/). Preprocess both blocks before splitting by engine.
#
# Usage: bash scripts/prepare.sh [CONFIG]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/study.yaml}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p logs
LOG="logs/prepare_$(date +%Y%m%d_%H%M%S).log"
{
    ${PYTHON} -m opctx prepare --config "${CONFIG}"
    echo "[prepare] done: data_processed/"
} 2>&1 | tee "${LOG}"
