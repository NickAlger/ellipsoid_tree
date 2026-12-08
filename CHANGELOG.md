# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project aims to adhere
to [Semantic Versioning](https://semver.org/).

## [0.4.0] — unreleased

Trees are now bounding volume hierarchies named by the shape of their
internal nodes — `AABBTree`, `BallTree` and `EllipsoidTree` — each generic
over the leaf object type. This is a breaking release; see the migration
table below and the design in `dev/DESIGN_bvh_families.md`.

### Added
- Ball and ellipsoid node families: `BallTree<Leaf>` and `EllipsoidTree<Leaf>`
  alongside `AABBTree<Leaf>`, for leaves of type `Point`, `AABB`, `Ball`,
  `Ellipsoid` or `Simplex`. Ellipsoid nodes approach the minimum-volume
  (Löwner–John) ellipsoid of their leaves and ball nodes the smallest
  enclosing ball (Frank–Wolfe with away steps on an exact farthest-point
  oracle), and are scaled to contain their leaves exactly. Every node also
  keeps its padded AABB, which screens first.
- `BuildOptions`: `fit` (`FitMode::from_leaves`, the default, or
  `from_children` for O(n) fitting), `relative_padding` (default √ε),
  `precompute` (per-leaf eigendecompositions and affine maps; default on),
  `tau`, `shape_regularization`, `shape_iterations` (refinement steps for
  ball and ellipsoid nodes, default 20; 0 keeps the cheaper moment-matched /
  box-centered fits), `num_threads`.
- Closest and farthest distances with witness points and certified bounds:
  `closest_points` / `farthest_points` (and `closest_distance` /
  `farthest_distance`) for pairs of objects; `tree.closest`, `closest_k`,
  `farthest`, `farthest_k` and their `_batch` / `point_*_batch` forms for
  tree queries; `closest_pair`, `farthest_pair` and `self_closest_pair`
  between trees. Closest distances cover every pair of shapes (GJK on
  support functions, closed forms where they exist, an optional Newton
  polish of the witness points) and are exactly 0 when `intersects` is true;
  farthest distances cover every pair except box–ellipsoid and
  ellipsoid–ellipsoid. `DistanceOptions`: `tolerance`, `max_iterations`,
  `polish`, `num_threads`.
- `rescale(factor)` for trees of ellipsoids or balls: reuses the topology and
  the precomputed eigendecompositions and refits only the node volumes.
- `collision_pairs(A, B)` for any two trees, whatever their node families and
  leaf types; `pick_batches` for any tree.
- `Point` leaf type; `center()`, `scaled()`, `symmetric_eigen()`, and
  `points_from_columns` / `boxes_from_columns` / `balls_from_columns` /
  `ellipsoids_from_columns` / `simplices_from_mesh`.
- Python: `et.AABBTree`, `et.BallTree`, `et.EllipsoidTree` take a list of
  typed objects or a `from_points` / `from_boxes` / `from_balls` /
  `from_ellipsoids` / `from_mesh` constructor; build options are keyword
  arguments; `et.EllipsoidTree[et.Simplex]` names the compiled class.
- `QueryOrder` (`automatic`, `spatial`, `as_given`) for batch queries: a
  trailing argument of `collisions_batch` / `point_collisions_batch` and
  `DistanceOptions::order`. Spatial order runs queries along a Morton curve
  of their centers for cache reuse; results keep the input order.
  `automatic` (default) reorders batches of at least 1024 queries.
- `num_threads` on `collision_pairs` and `self_collision_pairs` (also in
  Python); pair queries now run in parallel (default: all cores).
- `dev/perf/`: benchmark harness, profiling tools and prototypes behind the
  performance review (`dev/PERFORMANCE_REVIEW.html`).

### Performance
Items from the performance review; results are unchanged up to rounding
except where noted.
- Tree build partitions with `nth_element` instead of sorting (same trees);
  `geometric_sort` likewise. AABB-tree builds about 2x faster at 1e6.
- In 1D, Ball and Ellipsoid node volumes are the node interval (no fitting).
- Ellipsoid nodes prune with one evaluation of the Gilitschenski–Hanebeck
  function K(s0), a proof of disjointness costing one small Cholesky solve
  (prunes 99-100% of what the exact test does). The exact test uses it as an
  early exit, computes the eigenpairs in closed form for d = 2, 3, and
  minimizes K by safeguarded Newton.
- Distance searches: allocation-free node bounds; leaves ranked with the
  intersection kernel first; GJK stops once it proves a leaf beyond the
  current threshold; ties at the threshold pruned by the smallest index
  under each node (`BVH::min_external_index`), which makes distance-0
  queries over overlapping objects cheap.
- GJK keeps its simplex in place (one allocation set per call) with an
  in-place Cholesky for the affine subproblem.
- `closest_point_in_simplex` uses Wolfe's minimum-norm-point algorithm on the
  Gram matrix instead of enumerating all 2^K faces (enumeration remains as
  a fallback).
- Combined, on the review benchmarks (single thread unless noted): range
  queries over 1e5 ellipsoids 2.2x (AABB nodes) and 7.3x (ellipsoid nodes);
  closest object to an ellipsoid query 42x; closest point on a 3D mesh 4.5x;
  point location in a 1e6-cell mesh 2.2x; self pairs of 3e5 ellipsoids 5.8x
  on 2 threads.

- Leaf data lives in flat arrays laid out in tree order (box corners, ball
  centers and radii, ellipsoid centers with Q and lambda, simplex vertices
  with their affine maps), and trees no longer keep a copy of the objects.
  Memory held by a tree of 1e6 objects in 3D: 396 -> 272 B/object for
  ellipsoids, 484 -> 380 B/object for simplices; queries 9-27% faster on
  the memory-sensitive benchmarks.

### Changed
- Trees no longer store the objects they were built from: the caller
  manages its objects. `objects()` is removed (C++ and Python), and
  `object(i)` returns a copy reconstructed from the tree's data — exact for
  points, boxes, balls and simplices; for ellipsoids Sigma = Q diag(lambda)
  Q^T when precomputed, equal to the input up to rounding.
- `self_collision_pairs` and `collision_pairs` return pairs in an order that
  may vary with the thread count (it was already unspecified).
- Tree queries return exactly the brute-force result over `intersects`:
  every cell is one kernel shared by `intersects` and the trees, and pruning
  volumes are padded by `relative_padding * (||center||_inf + size)`, so
  rounding never loses an exactly tangent pair.
- An `Ellipsoid` is the set {x : (x−μ)ᵀ Σ⁻¹ (x−μ) ≤ 1}. `intersects` keeps an
  optional trailing `tau` (default 1) that scales every ellipsoid argument.
  Trees carry no τ after they are built.
- The tree partition splits along the widest spread of the leaf centers
  (not of the node box), so the topology depends only on the centers.
- Ball-ellipsoid tests use a scale-free 1D dual of the point-to-ellipsoid
  distance instead of the generalized eigensolver; ellipsoid-ellipsoid tests
  try a separating hyperplane before Gilitschenski–Hanebeck.
- `draw_tree` draws node volumes (boxes, circles or ellipses):
  `DrawTreeOptions` fields are `leaf_volumes`, `node_volumes`, `node_boxes`,
  `color_nodes_by_depth` and the matching styles.
- `dev/` is tracked (design documents).

### Migration

| 0.3 | 0.4 |
| --- | --- |
| `Box` | `AABB` |
| `aabb_tree.hpp`, raw `AABBTree(lo, hi)` | `bvh.hpp`, `BVH<AABB>(lo, hi)`; predicates take node indices |
| `BoxTree(boxes)` / `BoxTree(lo, hi)` | `AABBTree<AABB>(boxes)` / `AABBTree(boxes_from_columns(lo, hi))` |
| `BallTree(balls)` | `AABBTree<Ball>(balls)` (or `BallTree<Ball>` for ball nodes) |
| `BallTree(points, zeros)` (point cloud) | `AABBTree<Point>(points)` or `BallTree<Point>(points)` |
| `EllipsoidTree(ellipsoids, tau)` | `AABBTree<Ellipsoid>(ellipsoids, opts)` with `opts.tau = tau` (or `EllipsoidTree<Ellipsoid>`) |
| `SimplexTree(vertices, cells)` | `AABBTree(simplices_from_mesh(vertices, cells))` |
| `tree.collisions(q, tau)` | `tree.collisions(scaled(q, tau))` against a tree built (or rescaled) at the scale you want |
| `EllipsoidTree::rebuild(tau)`, `tau()` | `rescale(factor)`; `object(i)` is the scaled ellipsoid |
| `exact_ellipsoid_pruning` | removed (node tests are always exact and padded) |
| `intersects(p, X)` with a raw vector `p` | `intersects(Point{p}, X)`; tree queries still accept raw vectors |
| `bounding_box(E, tau)` | `bounding_box(E)` (tau still optional) |
| `Plot2D::add(E, tau, style)` | `Plot2D::add(E, style)` |
| `pick_ellipsoid_batches(tree, ...)` | `pick_batches(tree, ...)` |
| `tree_cut(const AABBTree&, k)` | `tree_cut(tree.bvh(), k)` (any family) |
| `SimplexMesh::cells_intersecting(E, tau)` | `cells_intersecting(scaled(E, tau))` |
| Python `et.Box`, `et.BoxTree`, `et.SimplexTree` | `et.AABB`, `et.AABBTree.from_boxes`, `et.AABBTree.from_mesh` |
| Python `et.EllipsoidTree(mus, Sigmas, tau)` | `et.AABBTree.from_ellipsoids(mus, Sigmas, tau=tau)` (or `et.EllipsoidTree...`) |
| Python `et.intersects(p_array, X)` | `et.intersects(et.Point(p_array), X)` |

[0.4.0]: https://github.com/NickAlger/ellipsoid_tree/releases/tag/v0.4.0

## [0.3.0] — 2026-08-18

### Added
- `box_forest.hpp`: compact box-forest summaries of AABB trees (`tree_cut`)
  and conservative candidate queries against them (`forest_query`) — the
  pure-geometry half of a distributed halo protocol.

[0.3.0]: https://github.com/NickAlger/ellipsoid_tree/releases/tag/v0.3.0

## [0.2.0] — 2026-07-20

### Changed
- **Breaking: the import name, C++ namespace, include directory and CMake
  package are renamed `etree` → `ellipsoid_tree`.** The distribution name
  (`ellipsoid-tree`) and the repository are unchanged, so `pip install
  ellipsoid-tree` is unaffected; only `import etree` → `import ellipsoid_tree`
  and `#include "etree/..."` → `#include "ellipsoid_tree/..."` change, along
  with `find_package(etree)` → `find_package(ellipsoid_tree)`, the target
  `etree::etree` → `ellipsoid_tree::ellipsoid_tree`, and the `ETREE_` macro and
  CMake-option prefix → `ELLIPSOID_TREE_`.

  The old name collided with [The Etree Library](https://www.cs.cmu.edu/~droh/papers/etree-tr.pdf)
  (Tu, O'Hallaron and López, CMU Quake project) — an established C library for
  manipulating large octrees on disk, used to build finite element meshes for
  earthquake simulation. That is the same problem domain as this library, so a
  shared name risked genuine confusion as well as concrete `find_package` and
  include-path conflicts for any project using both. (`etree` is also widely
  read as XML's ElementTree, via `xml.etree` and `lxml.etree`.) No short alias
  is shipped; documentation and tests use a reader-chosen
  `import ellipsoid_tree as et`.

[0.2.0]: https://github.com/NickAlger/ellipsoid_tree/releases/tag/v0.2.0

## [0.1.0] — 2026-07-18

Initial public release.

### Added
- Exact pairwise intersection tests (`intersects`) across points, boxes, balls,
  ellipsoids, and simplices, with segment and halfspace query objects — a full
  table of closed-form and solver-backed cells, exact to documented tolerance.
- Spatial trees `BoxTree`, `BallTree`, `EllipsoidTree`, `SimplexTree` with
  tree-vs-object `collisions`, tree-vs-tree `collision_pairs`, and
  `self_collision_pairs` (the overlap graph of a family).
- `SimplexMesh`: point location with barycentric coordinates, closest boundary
  point, CG1 finite-element evaluation, and mesh × ellipsoid / mesh × mesh queries.
- `KDTree` k-nearest-neighbor queries, axis-alternating `geometric_sort`, and
  greedy non-overlapping ellipsoid batch picking.
- Optional zero-dependency 2D visualization (`etree/plot2d.hpp`): SVG and PNG.
- Python bindings (pybind11) with a NumPy interface (points are `(n, d)` rows);
  figures render inline in Jupyter.
- Doxygen API reference published to GitHub Pages.
- CMake install/export (`find_package(etree)`) and a pip package
  (`ellipsoid-tree`; import name `etree`).

[0.1.0]: https://github.com/NickAlger/ellipsoid_tree/releases/tag/v0.1.0
