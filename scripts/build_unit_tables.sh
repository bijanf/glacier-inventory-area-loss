#!/usr/bin/env bash
# Unit tables of all pairs of outlines: one table per pair table in pairs/ and region.
# Inputs under $GLACIER_WORK/data_external and $GLACIER_HUGONNET (see README); outputs under $GLACIER_WORK/evidence.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${GLACIER_WORK:-$REPO}"
GEO="${GLACIER_HUGONNET:-$WORK/data_external/hugonnet}"
POLY="$WORK/data_external/polygons/glims"
INV="$WORK/data_external/polygons/rgi62"
EV="$WORK/evidence"
mkdir -p "$EV/polygon_pairs" "$EV/polygon_pairs_added" "$EV/t1b"

build() {  # build OUT_CSV REGIONS PAIR_TABLE
    python "$REPO/scripts/build_polygon_pair_dataset.py" "$POLY" "$INV" "$GEO" "$1" "$2" "$REPO/pairs/$3"
}

build "$EV/polygon_pairs/polygon_pairs.csv" all polygon_pairs.csv
for r in 1 5 10 11 16 18; do
    build "$EV/polygon_pairs_added/added_r$r.csv" "$r" polygon_pairs_added.csv
done
for r in 13 14; do
    build "$EV/polygon_pairs_added/hma_r$r.csv" "$r" polygon_pairs_hma.csv
done
build "$EV/polygon_pairs_added/hma2_r13.csv" 13 polygon_pairs_hma2.csv
build "$EV/polygon_pairs_added/svalbard_r7.csv" 7 polygon_pairs_svalbard.csv
build "$EV/polygon_pairs_added/hunza_r14.csv" 14 polygon_pairs_hunza.csv
for r in 13 14 15; do
    build "$EV/polygon_pairs_added/wchina_r$r.csv" "$r" polygon_pairs_wchina.csv
done
for name in alps1 austria caucasus_ru norway nnorway; do
    build "$EV/t1b/${name}_units.csv" all "$name.csv"
done
