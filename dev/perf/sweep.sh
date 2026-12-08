# single-thread scaling sweep
run(){ timeout 900 build/b_$1_$2 "${@:3}"; }
for d in 2 3; do
 for N in 10000 100000 1000000; do
  run AABB Simplex pointloc $d $N 100000 1
  run AABB Ellipsoid pointloc $d $N 100000 1
  run Ball Ellipsoid pointloc $d $N 100000 1
  run AABB Ellipsoid range $d $N 20000 1
  run Ball Ellipsoid range $d $N 20000 1
  run AABB Ellipsoid selfpairs $d $N 0 1
  run AABB Ellipsoid closest $d $N 20000 1
  run AABB Simplex closest $d $N 20000 1
  run AABB Ellipsoid selfclosest $d $N 0 1
  run AABB Ball farthest $d $N 20000 1
 done
 for N in 10000 100000; do
  run Ellipsoid Ellipsoid pointloc $d $N 100000 1
  run Ellipsoid Ellipsoid range $d $N 20000 1
  run Ellipsoid Ellipsoid selfpairs $d $N 0 1
  run Ellipsoid Ellipsoid closest $d $N 20000 1
  run Ball Ellipsoid selfpairs $d $N 0 1
  run Ball Ellipsoid closest $d $N 20000 1
 done
done
