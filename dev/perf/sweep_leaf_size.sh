#!/usr/bin/env bash
# leaf_size sweep: for every config and tree type, runs the suite binary once
# per leaf size (ET_LEAF_SIZE), back to back, so the sizes of one tree type
# see the same machine phase.
#   sweep_leaf_size.sh BUILD OUT "B1 B2 ..." [CONFIG...]
# CONFIG, FAMILIES, LEAVES and REPS as in ab_suite.sh. Default configs: 2D
# and 3D at N = 1e5. Analyze with: python3 leaf_size_table.py OUT
set -u
BUILD=$1; OUT=$2; SIZES=$3; shift 3
CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then
  CONFIGS=("2 100000 20000 1" "3 100000 20000 1")
fi
for cfgf in "${CONFIGS[@]}"; do
  cfg=${cfgf%%:*}
  fams=${FAMILIES:-AABB Ball Ellipsoid}
  [ "$cfg" != "$cfgf" ] && fams=${cfgf#*:}
  for f in $fams; do for l in ${LEAVES:-Point AABB Ball Ellipsoid Simplex}; do
    for B in $SIZES; do
      echo "# $f $l $cfg B=$B" >&2
      ET_LEAF_SIZE=$B timeout 3600 "$BUILD/s_${f}_${l}" $cfg ${REPS:-1} >> "$OUT" || echo "# FAILED $f $l $cfg B=$B" >&2
    done
  done; done
done
