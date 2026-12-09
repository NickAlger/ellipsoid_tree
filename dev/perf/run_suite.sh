#!/usr/bin/env bash
# Run the benchmark suite for every tree type and append the lines to a file.
#   run_suite.sh BUILD_DIR OUT [CONFIG...]
# A CONFIG is "d N M threads". Default configs cover 1D-3D at 1e5 (all tree
# types) and 3D at 1e6 (AABB trees only: fitted families take minutes to build
# there). FAMILIES / LEAVES (space-separated) restrict the tree types.
# Compare two runs with compare.py.
set -u
BUILD=$1; OUT=$2; shift 2
CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then
  CONFIGS=("1 100000 20000 1" "2 100000 20000 1" "3 100000 20000 1" "3 1000000 50000 1:AABB")
fi
for cfgf in "${CONFIGS[@]}"; do
  cfg=${cfgf%%:*}
  fams=${FAMILIES:-AABB Ball Ellipsoid}
  [ "$cfg" != "$cfgf" ] && fams=${cfgf#*:}
  for f in $fams; do for l in ${LEAVES:-Point AABB Ball Ellipsoid Simplex}; do
    echo "# $f $l $cfg" >&2
    timeout 3600 "$BUILD/s_${f}_${l}" $cfg >> "$OUT" || echo "# FAILED $f $l $cfg" >&2
  done; done
done
