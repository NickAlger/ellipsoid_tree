#!/usr/bin/env bash
# Interleaved A/B run of the benchmark suite: for every config and tree type,
# runs the A binary and the B binary back to back (alternating which goes
# first), so slow phases of a shared machine hit both versions alike.
#   ab_suite.sh BUILD_A BUILD_B OUT_A OUT_B [CONFIG...]
# CONFIG, FAMILIES and LEAVES as in run_suite.sh. The whole sequence runs
# ROUNDS times (default 3), and compare.py takes the minimum over rounds:
# slow phases of the machine last up to minutes, longer than the repeats
# inside one process (REPS, default 1, passed to the binaries), so
# repeats spread over the run filter them out better.
# ENV_A / ENV_B: environment settings for the A / B binaries, e.g.
# ENV_B="ET_LEAF_SIZE=8". Compare with: python3 compare.py OUT_A OUT_B
set -u
A=$1; B=$2; OA=$3; OB=$4; shift 4
CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then
  CONFIGS=("1 100000 20000 1" "2 100000 20000 1" "3 100000 20000 1" "3 1000000 50000 1:AABB")
fi
flip=0
for round in $(seq ${ROUNDS:-3}); do
echo "# round $round" >&2
for cfgf in "${CONFIGS[@]}"; do
  cfg=${cfgf%%:*}
  fams=${FAMILIES:-AABB Ball Ellipsoid}
  [ "$cfg" != "$cfgf" ] && fams=${cfgf#*:}
  for f in $fams; do for l in ${LEAVES:-Point AABB Ball Ellipsoid Simplex}; do
    echo "# $f $l $cfg" >&2
    if [ $flip -eq 0 ]; then order="A B"; else order="B A"; fi
    flip=$((1 - flip))
    for w in $order; do
      if [ $w = A ]; then bin=$A; out=$OA; envs=${ENV_A:-}; else bin=$B; out=$OB; envs=${ENV_B:-}; fi
      env $envs timeout 3600 "$bin/s_${f}_${l}" $cfg ${REPS:-1} >> "$out" || echo "# FAILED $w $f $l $cfg" >&2
    done
  done; done
done
done
