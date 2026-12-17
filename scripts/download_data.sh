#!/usr/bin/env bash
# Download the public NASA data sets used by the study and place the files
# where configs/study.yaml expects them:
#
#   data_source/N-CMAPSS_DS01-005.h5, ..., N-CMAPSS_DS08c-008.h5
#   data_source/cmapss/train_FD001.txt, ..., train_FD004.txt
#
# Sources (NASA Prognostics Center of Excellence data set repository,
# https://www.nasa.gov/ames/intelligent-systems/pcoe-2/pcoe-data-set-repository/):
#   6. Turbofan Engine Degradation Simulation (C-MAPSS)
#   17. Turbofan Engine Degradation Simulation-2 (N-CMAPSS)
# The N-CMAPSS archive is large: its HDF5 files take about 28 GB once extracted.
#
# Usage: bash scripts/download_data.sh [cmapss|ncmapss|all]
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT="${1:-all}"
CMAPSS_URL="https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
NCMAPSS_URL="https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip"
DL=data_source/downloads
mkdir -p "$DL" data_source/cmapss

# Extract an archive and every archive found inside it.
extract_all() {
    local zip="$1" dir="$2"
    mkdir -p "$dir"
    unzip -o -q "$zip" -d "$dir"
    local more=1
    while [ "$more" -eq 1 ]; do
        more=0
        while IFS= read -r -d '' z; do
            if [ ! -e "$z.done" ]; then
                unzip -o -q "$z" -d "$(dirname "$z")" && touch "$z.done" && more=1
            fi
        done < <(find "$dir" -name '*.zip' -print0)
    done
}

if [ "$WHAT" = "cmapss" ] || [ "$WHAT" = "all" ]; then
    [ -s "$DL/cmapss.zip" ] || curl -L --fail -o "$DL/cmapss.zip" "$CMAPSS_URL"
    extract_all "$DL/cmapss.zip" "$DL/cmapss"
    for s in FD001 FD002 FD003 FD004; do
        f="$(find "$DL/cmapss" -name "train_${s}.txt" | head -n 1)"
        [ -n "$f" ] || { echo "train_${s}.txt not found in the C-MAPSS archive"; exit 1; }
        cp "$f" data_source/cmapss/
    done
    echo "[download] C-MAPSS: data_source/cmapss/"
fi

if [ "$WHAT" = "ncmapss" ] || [ "$WHAT" = "all" ]; then
    [ -s "$DL/ncmapss.zip" ] || curl -L --fail -o "$DL/ncmapss.zip" "$NCMAPSS_URL"
    extract_all "$DL/ncmapss.zip" "$DL/ncmapss"
    for s in DS01 DS02 DS03 DS04 DS05 DS06 DS07 DS08a DS08c; do
        f="$(find "$DL/ncmapss" -name "N-CMAPSS_${s}*.h5" | head -n 1)"
        [ -n "$f" ] || { echo "N-CMAPSS_${s}*.h5 not found in the N-CMAPSS archive"; exit 1; }
        mv "$f" data_source/
    done
    echo "[download] N-CMAPSS: data_source/"
fi
echo "[download] the archives in $DL can be deleted"
