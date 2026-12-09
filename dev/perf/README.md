# Performance work: tools, prototypes and notes

This folder holds everything behind the performance review
([`../PERFORMANCE_REVIEW.html`](../PERFORMANCE_REVIEW.html), revision 2). It is
meant to let a later session pick the work up. The review has the full
catalog of proposed changes (IDs A1–F2), with the problem, the change, the
expected gain, and the costs and tradeoffs for each. This README covers how to
reproduce the numbers, what each file does, and what has been decided so far.

Nothing here is compiled by the main CMake build or tested by CI.

## Decisions so far (from the review discussion)

1. **Correctness gate.** A change is acceptable if it is a stable algorithm that
   computes the same mathematical function. Bitwise reproducibility and the order
   of returned results don't matter: rounding, summation order and convergence
   path may all change. Query results must stay exact (containment and the
   narrow phase).
2. **Options over choices.** Where a tradeoff has real use cases on both sides,
   expose it as an option with a sensible default rather than picking one. The
   proposed options are listed in the review's "Revision 2" section:
   `leaf_size`, `keep_objects`, batch `reorder`, a fixed-dimension switch, and
   `num_threads` on the pair functions.
3. **The Ellipsoid tree stays an ellipsoid tree.** Speed it up as an ellipsoid
   tree; don't turn it into an AABB tree. Item C3 (the K(s₀) certificate) is the
   model for this.
4. **Flat arrays first, fixed dimension only where it pays.** Measured with
   `proto_flat_vs_fixed`: flat contiguous arrays with allocation-free runtime-d
   loops recover nearly all of the gain for simple kernels. Compile-time d is
   still worth it for small eigensolves (4–5×) and for traversal inner loops
   (1.05–1.6×).

## Status

| Item | State |
|---|---|
| Phase 1: B1, B5, C3, E1, E2, D2, C2, D1 | Done (commits 33a5dfc to f178782) |
| Phase 2: E3, E4, E5, C4 | Done (commits e9d1473 to 89ee5b5) |
| A2 flat leaf storage | Done (commits 19c5092, 85dc374): flat tree-order arrays, and trees no longer keep the objects (`objects()` removed, `object(i)` reconstructs). Memory held per object, 1e6 in 3D: 396 -> 272 B (ellipsoids), 484 -> 380 B (simplices); queries 9-27% faster on memory-sensitive benchmarks. Measuring memory: RSS does not show the saving (glibc keeps the freed input copy for reuse); use mallinfo2, and add hblkhd to uordblks, since large arrays are mmapped and uordblks alone misses them. |
| A1 compile-time dimension | Not planned (the user's call: compile cost, and doubts about the large-array regime). C4 uses fixed-size types only inside the ellipsoid kernel. |
| Phase 3: C1 | In progress, one step at a time (the user's plan), each benchmarked with the suite below; see "Phase 3 log". |
| Phase 3: B2, B3/B4, B6 | Undecided |

Measured with the `bench` binaries, 3D, single thread unless noted
(original → now):

| Benchmark | Original | Now |
|---|---|---|
| Point location, 10⁶-cell mesh | 5.93 µs | 2.75 µs |
| Closest point on a mesh, 10⁵ | 38.3 µs | 8.5 µs |
| Closest ellipsoid to a point, 10⁵ | 28.1 µs | 6.6 µs |
| Closest ellipsoid to an ellipsoid, 10⁵ | 1467 µs | 34.5 µs |
| Range query, AABB nodes, 10⁵ ellipsoids | 130 µs | 60 µs |
| Range query, Ellipsoid nodes, 10⁵ | 250 µs | 34 µs |
| Self pairs, 3·10⁵ ellipsoids, 2 threads | 11.2 s | 1.9 s |
| AABB build, 10⁶ points | 2.9 s | 1.3 s |
| 10-NN, 10⁶ points | 30 µs | 19 µs |

k-NN is still far from the `KDTree` (about 4 µs): the leaf distance for
points still builds witness vectors, and the tree has one point per leaf
(C1 leaf buckets would help most there).

## Where each item lives in the library

| Item | Starting point |
|---|---|
| B1 nth_element topology | `bvh.hpp`, `BVH::build_topology` (replace the `std::sort` with `std::nth_element` at `heap_left_size`) |
| B3/B4/B5 node fits | `bvh.hpp`: `argmax_items`, `fit_ball`, `fit_ellipsoid`, `VolumeFamily<...>::fit` |
| C3 ellipsoid node test | `object_tree.hpp`, the `detail::node_test` overloads; the working prototype is the `KCERT` text in `instrument.py` |
| C4 ellipsoid kernel | `intersections.hpp`, ellipsoid–ellipsoid `kernel` (K(s₀) also works as an early exit there) |
| C2 batch reordering | `object_tree.hpp`, `batch(...)` and the `*_batch` members |
| D1 parallel pairs | `bvh.hpp` `visit_pairs`; `object_tree.hpp` `collision_pairs` / `self_collision_pairs` |
| D2, E1, E2, E3 | `detail/distance_search.hpp`: `center_separation_bound`, `closest_node_bound`, `best_first`, `nearest_objects`, `best_pair`; `distances.hpp` `closest()` |
| E4 GJK | `distances.hpp`, `gjk_closest`, `affine_minimizer` |
| A2 flat storage | `object_tree.hpp` `LeafStore<...>` (leaf data and `precompute`), and the node arrays in `BVH` |

## Building

```sh
cd dev/perf
make -j2 bench          # build/b_<Family>_<Leaf> for 3 families x 4 leaf types
make -j2 tools protos   # profiling tools and prototypes
make -j2 instrumented   # phases, counts2, aniso_counts (patched header copy)
make -j2 kcert          # Ellipsoid benchmark + sheet test with the K(s0) node test
```

Each translation unit takes about a minute. Eigen is taken from `EIGEN`
(default `/usr/include/eigen3`). The default flags are
`-O3 -DNDEBUG -g -fno-omit-frame-pointer`, so `perf` call graphs work.
`-march=native` was measured to make no difference (review F2).

`instrument.py OUT [--kcert]` copies `include/` and patches the copy: build-phase
timers (`g_phase`), distance-search counters (`g_cnt`) and, with `--kcert`, the
C3 node test. Every patch asserts its anchor text, so if the library changes
and an anchor stops matching, the script fails loudly.

## The benchmark harness

`workloads.hpp` generates the test data. Every workload is scaled so that each
object overlaps O(1) others as N grows (spacing h = N^(-1/d)):

- **Ellipsoids:** centers uniform in [0,1]^d, random orientation, semi-axes
  0.4–1.6 h.
- **Balls:** centers uniform, radius 0.4–1.6 h.
- **Points:** uniform in [0,1]^d.
- **Simplices:** a Kuhn triangulation of a jittered grid, so about N cells that
  tile the cube.

`bench.cpp` (built as `b_<Family>_<Leaf>`):

```
b_<F>_<L> SCENARIO d N [M] [threads=1] [shape_iterations=20] [from_children=0]
```

| Scenario | Measures |
|---|---|
| `build` | build time and RSS growth |
| `pointloc`, `firsthit` | `point_collisions_batch` and per-point `first_collision` over M uniform points |
| `range` | `collisions_batch` with M ellipsoid queries the same size as the leaves |
| `selfpairs`, `pairs` | `self_collision_pairs`; `collision_pairs` against a second tree |
| `closest`, `closest_nopolish`, `closest_ell` | `point_closest_batch`, with the polish on or off; `closest_batch` with ellipsoid queries |
| `farthest` | `point_farthest_batch` |
| `knn` | `closest_k` with k = 10, compared with `KDTree` (Point leaves only) |
| `selfclosest`, `closestpair` | `self_closest_pair`, `closest_pair` |

Every run prints one line of `key=value` fields. `sweep.sh` is the
single-thread scaling sweep behind the review's charts; its output is
`results/sweep_single_thread.txt`. It expects the binaries in `build/`.

## Benchmark suite (Phase 3)

Phase 3 changes are measured with one suite over every tree type (3
families x 5 leaf types), every query kind and tree pairs. `suite.cpp` is
built as `s_<Family>_<Leaf>` (`make -j1 suite`; `INC=` and `BUILD=` build
it against another checkout, e.g. a `git worktree` of the previous step):

```
s_<F>_<L> d N M [threads=1] [reps=3]
```

It builds one tree of N objects and reports build time, memory held per
object (mallinfo2), `collide_<kind>` (`collisions_batch` with M queries of
each kind, sized like the leaves), `self_pairs`, `pairs_<kind>`
(`collision_pairs` against a second tree of M objects of each kind; time per
object of that tree), `closest_point`, `closest_ellipsoid`, `knn10` and
`closest_pair`. Every time is the minimum over `reps` runs (more for very
short ones).

The machine this was developed on is a shared 2-core VM, and single runs
are noisy: two runs of the same binaries differed by up to 2x on single
cases (and 5-10% typically), in phases lasting minutes. So:

- `ab_suite.sh BUILD_A BUILD_B OUT_A OUT_B [CONFIG...]` runs the two
  versions back to back for each tree type, alternating which goes first,
  so slow phases hit both alike. This is the way to compare two steps.
  `run_suite.sh BUILD OUT` runs one version alone.
- Default configs: 1D, 2D and 3D at N = 1e5 (M = 2e4) for all 15 tree
  types, and 3D at N = 1e6 (M = 5e4) for AABB trees. `FAMILIES` and
  `LEAVES` restrict the tree types.
- `compare.py A B` prints the speedup A/B case by case; `--summary` prints
  one line per operation (geometric mean, range, and per leaf type).
- Don't compile while a timing run is going on; the suite binaries need
  `-j1` on a 7 GB machine.

Results are in `results/c1/`.

## Phase 3 log

Each step is measured with `ab_suite.sh` against the step before it (3
rounds, minimum over rounds); `results/c1/` has the raw files.

- **Step 0** (a0e5ca8): allocation-free ranking of point-point and
  point-box leaves. Only single, noisy runs of the old suite format exist
  for it (`noise_single_run_*`); they cannot resolve it.
- **Step 1** (2b94731): depth-first node numbering, the tree unchanged.
  Against step 0 (`ab_s0.txt`, `ab_s1.txt`, `step1_vs_step0_summary.txt`),
  geometric mean of the speedup over all operations and tree types:
  1D 1e5 1.02, 2D 1e5 1.00, 3D 1e5 0.98, 3D 1e6 0.94 (queries); build
  1.03-1.06 at 1e5, 1.19 at 1e6. So no gain by itself, and a few percent
  lost on large trees: the children and the leaf test now come from the
  stored ranges (two loads from two arrays) instead of heap arithmetic.
  Single cases moved by up to +-30% in both directions consistently over
  rounds (e.g. Ball tree of balls 0.7x, Ball tree of points 1.5x on ball
  queries), but a separate small benchmark of the Ball-of-balls case
  shows no difference (3.46 vs 3.43 us): those are code-generation
  effects of the large suite translation units, so single cases of the
  suite are only trustworthy to about +-30%; the geometric means are what
  to read.

- **Step 2** (0e04445, 0648e3a, 8d3890d): `BuildOptions::leaf_size`
  (default 1: trees as before). Leaf nodes hold up to leaf_size objects;
  a node's topology is one 16-byte record. Three findings shaped it:
  1. Without per-object bounds, distance queries on expensive leaves ran
     the exact solver for every object of a reached leaf node (3-6x slower
     at leaf size 16). Objects of multi-object leaves now get their own
     bound (box and center line, computed on the fly) and enter the
     best-first heap individually.
  2. Without per-object box screening, range queries and pairs ran the
     exact kernel on every object (simplex queries on point leaves 2.9x
     slower at 8). Objects are now screened by their padded boxes, computed
     on the fly; for tree pairs once per leaf-node pair, not per object pair.
  3. Point-ball ranking needed a closed form to be cheap enough to skip the
     per-object bound.
  `sweep_s4.txt` / `sweep_s4_tables.txt` is the leaf-size sweep of the
  final version (single round: single cases +-30%). Geometric mean over all
  tree types, leaf size 8 vs 1: build 0.68, knn10 0.69, pairs 0.64-0.99,
  self pairs 0.74, range queries 0.87-1.03, closest_point 0.92,
  closest_pair 1.34 (B^2 object pairs per leaf-node pair). By leaf type,
  queries only: Point 0.82, AABB 0.80, Ball 0.77, Ellipsoid 0.98, Simplex
  1.03. Memory per object at 8 vs 1, 3D 1e5 box trees: points 172 -> 46 B,
  ellipsoids 272 -> 146 B, simplices 380 -> 254 B. Weak spots at 8: point
  location in trees of ellipsoids (2.5x) and simplices (1.4x), where the
  stored leaf box used to reject almost every object, and closest_pair.

  Step 2 at leaf size 1 against step 1 (`ab_s1_vs_s4.txt`,
  `ab_s4_B1.txt`, 3 rounds; memory is not comparable there: the suite's
  memory measure changed in between): queries 0.90-0.96 (geometric mean
  by config), build 0.97-0.98. Focused benchmarks traced the loss to
  inlining: with the multi-object code in the same functions, GCC stopped
  inlining e.g. the point-in-simplex kernel into the traversal (point
  location 1.80 -> 1.89 us). Range queries and closest_pair now have
  separate instantiations for one and several objects per leaf node;
  point location is back at 1.81 vs 1.82 us. closest_pair on 1e5
  ellipsoids stays about 15% slower (20.4 vs 23.7 us; the profiles match
  function by function).

## Profiling tools

| File | What it shows |
|---|---|
| `kernels.cpp` | ns per call for every intersection kernel, closest-point kernel, GJK and eigendecomposition (`kernels 2`, `kernels 3`) |
| `gjkiters.cpp` | GJK iteration counts against tolerance, for ellipsoid pairs |
| `counts.cpp` | node tests, leaf kernels and hits per query, by family and N |
| `counts2.cpp` (instrumented) | closest-query search: node bounds, leaf evaluations, leaves at distance 0, leaves rejected after a full solve |
| `phases.cpp` (instrumented) | build time split into prepare, topology, boxes, fit and measure, for all 10 tree types |
| `fitcost.cpp` | cost of the farthest-point oracle, exact and cheap, and tree branch-and-bound against a brute-force scan |
| `nodetest.cpp` | how much pruning the exact ellipsoid node test adds over the center-line plane |
| `qorder.cpp` | batch point location with queries in random order and in geometric order |
| `aniso.cpp`, `aniso_counts.cpp` | the curved, slanted 3D sheet workload: times and counts for all three families |
| `memtest.cpp` | memory a tree holds per object, and the input objects, from `mallinfo2` (small and mmapped blocks) |
| `python_overhead.py` | cost of wrapping objects in Python and converting batch results |

For CPU profiles: `perf record -F 999 -g build/b_... ; perf report --no-children`.
In the cloud container used for the review, perf lived at
`/usr/lib/linux-tools-6.8.0-155/perf`, and only software sampling worked (no
hardware counters).

## Prototypes (each checks its answers against the library)

| File | Review item | What it does |
|---|---|---|
| `proto_fixed.cpp` | A1, C4, E4 | fixed-dimension box test, point-in-ellipsoid, ellipsoid kernel and GJK against the library |
| `proto_flat_vs_fixed.cpp` | A2 vs A1 | flat arrays with runtime-d loops, Eigen Map, inline capacity and fixed D; eigensolve variants; point-location traversal |
| `proto_pl.cpp` | C1, C2 | point location with fixed size, heap or preorder layout, leaf buckets B = 4, 8, 16, and sorted queries |
| `proto_knn.cpp` | E1 | allocation-free best-first k-NN on the same tree, against `KDTree` (timed only; ignores padding) |
| `proto_topology.cpp` | B1, B2 | `nth_element` against sort, with the same tree; naive level parallelism |
| `proto_hierfit.cpp` | B3 | ball fits with a branch-and-bound farthest-point oracle over the fitted subtree |
| `proto_kcert.cpp` | C3 | pruning power and cost of K(s₀) and golden-section refinements against the exact test |

## Results (`results/`)

These are raw outputs from the review session. Times are single-threaded unless
a file says otherwise.

- `sweep_single_thread.txt`: all scenarios, d = 2, 3, N = 10⁴–10⁶. The 3D
  `selfclosest` at 10⁶ was stopped after it ran past 10 minutes.
- `threads_1_vs_2.txt`: thread scaling.
- `phases_{2,3}_1e5.txt`: build phase breakdowns.
- `build_d2_1e5.txt`: all 12 combinations, 2D, 10⁵.
- `counts.txt`: search counts.
- `fitmodes.txt`: build time against query time for the fit options.
- `aniso.txt`: the curved-sheet workload.
- `d1.txt`: 1D runs.

## Machine and caveats

- **Machine:** 2-core Intel Xeon at 2.3 GHz, 7 GB RAM, and a 260 MB L3. The
  large L3 hides cache effects that 10⁶-object trees would show on desktop
  hardware, so layout gains (C1, C2) are probably understated.
- **Compiler:** GCC 13.3, Eigen 3.4.
- **Noise:** run-to-run noise is about ±10%.
- **Threads:** scaling beyond 2 threads is extrapolated, not measured.
- **Compile memory:** the 12 benchmark binaries need roughly 1–1.5 GB each to
  compile. The Python bindings need about 2.8 GB per tree class.
