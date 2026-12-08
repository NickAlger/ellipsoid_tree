# ellipsoid_tree

**Exact intersection tests, distances, and bounding volume hierarchies for ellipsoids and friends.**
Points, boxes, balls, ellipsoids, and simplices in R^d. Does it intersect,
how close is it, how far does it reach, and which points realize that: for
single pairs, against a whole family through a tree, and between two
families at once, with box, ball or ellipsoid tree nodes. Every tree query
returns exactly what a brute-force loop would. Header-only C++17 with Python
bindings; Eigen is the only dependency.

[![CI](https://github.com/NickAlger/ellipsoid_tree/actions/workflows/ci.yml/badge.svg)](https://github.com/NickAlger/ellipsoid_tree/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-API%20reference-blue)](https://nickalger.github.io/ellipsoid_tree/)
[![PyPI](https://img.shields.io/pypi/v/ellipsoid-tree?cacheSeconds=3600)](https://pypi.org/project/ellipsoid-tree/)
[![Python versions](https://img.shields.io/pypi/pyversions/ellipsoid-tree?cacheSeconds=3600)](https://pypi.org/project/ellipsoid-tree/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<p align="center">
<img src="docs/img/ellipsoid_tree_queries__tree_queries.svg" width="640">
</p>

*An `EllipsoidTree` over a family of anisotropic ellipsoids: the top three
levels of node ellipsoids, each close to the minimum-volume ellipsoid
containing its leaves, and the ellipsoids (vermillion) hit by a point, a box
and an ellipsoid query (blue) ([example](docs/examples/ellipsoid_tree_queries.md)).
The figures throughout are 2D because the built-in visualization is 2D; the
library itself is dimension-generic.*

## The design in one idea

ellipsoid_tree is organized around a small closed system:

**Objects.** Five geometric types — `Point`, `AABB`, `Ball`, `Ellipsoid`,
`Simplex`. A `Simplex` may be
lower-dimensional (a point, segment, or triangle embedded in R^d). Two more
types participate as queries only: `Segment` and `Halfspace`.

**Trees named by their nodes.** A tree is a bounding volume hierarchy, named
(as in the literature) by the shape of its internal nodes: `AABBTree<Leaf>`,
`BallTree<Leaf>` and `EllipsoidTree<Leaf>`, each over leaves of any object
type — so `BallTree<Point>` is the classical ball tree and
`EllipsoidTree<Ellipsoid>` an ellipsoid tree over ellipsoids. All of them
share one heap-layout topology and one set of traversal algorithms; only the
per-node volumes differ. (`SimplexMesh` adds mesh connectivity on top of an
`AABBTree<Simplex>`.)

**Intersections at three levels**, all built from one table of exact
pairwise tests ([below](#the-intersection-table)):

| level | call | what you get |
| --- | --- | --- |
| object × object | `intersects(A, B)` | one exact test |
| tree × object | `tree.collisions(B)` | every member of a family intersecting `B` |
| tree × tree | `collision_pairs(T1, T2)` | every intersecting pair between two families, in one simultaneous descent of both trees (of any node and leaf types) |

The diagonal of the third level is self-collision
(`tree.self_collision_pairs()`), which yields the overlap graph of a family:
the input to [batch picking](docs/examples/batch_picking.md). Tree × tree
over two meshes' cell trees is [mesh × mesh collision](docs/examples/mesh_mesh.md),
the kernel of supermeshing.

**Distances at the same three levels**, built from one table of pairwise
distance routines ([below](#the-distance-tables)). Each result is a
distance, a pair of points realizing it, and a certified bound:

| level | call | what you get |
| --- | --- | --- |
| object × object | `closest_points(A, B)`, `farthest_points(A, B)` | the distance, a witness pair of points, and a certified lower (closest) or upper (farthest) bound |
| tree × object | `tree.closest(B)`, `tree.farthest(B)`, `tree.closest_k(B, k)` | the closest (farthest) objects of a family, by best-first branch and bound |
| tree × tree | `closest_pair(T1, T2)`, `farthest_pair(T1, T2)`, `self_closest_pair(T)` | the closest (farthest) pair between two families, or within one |

<p align="center">
<img src="docs/img/distance_queries__distance_queries.svg" width="520">
</p>

*Closest (green) and farthest (vermillion) objects of a triangle and of a
point, with the pairs of points realizing each distance
([example](docs/examples/distance_queries.md)).*

## The intersection table

The algorithm behind each cell of `intersects` (all exact; solver-backed
cells to documented tolerance). See the
[visual gallery of every pair](docs/examples/intersections_gallery.md).

| ∩ | `Point` | `AABB` | `Ball` | `Ellipsoid` | `Simplex` |
| --- | --- | --- | --- | --- | --- |
| **`Point`** | equality | coordinate bounds | distance | Mahalanobis test (principal axes) | affine coordinates |
| **`AABB`** | | interval overlap | clamped closest point | projected coordinate-descent QP | phase-I LP |
| **`Ball`** | | | center distance | 1D dual of the point-to-ellipsoid distance | face-enumeration projection (Euclidean) |
| **`Ellipsoid`** | | | | separating hyperplane, then the Gilitschenski–Hanebeck criterion via eigenproblem + 1D minimization | face-enumeration projection in the Σ⁻¹ metric |
| **`Simplex`** | | | | | phase-I LP (convex hull vs convex hull) |

Query-only columns: a `Segment` is tested by the slab method (box),
projection (ball), a 1D quadratic (ellipsoid), or coordinate intervals
(simplex); a `Halfspace` is a closed-form support-function comparison
against everything.

Conventions: an `Ellipsoid` is the set {x : (x−μ)ᵀ Σ⁻¹ (x−μ) ≤ 1} with Σ
symmetric positive definite; an optional trailing τ in `intersects` scales
every ellipsoid argument (Σ ← τ²Σ, as `scaled(E, τ)` does). All objects are
solid and closed, so touching counts as intersecting. Each cell is one
kernel shared by `intersects` and the trees, and every volume used only for
pruning is padded by a relative √ε, so tree queries return exactly what a
brute-force loop over `intersects` returns — exact tangencies included.

## The distance tables

The algorithm behind each cell of `closest_points` and `farthest_points`.
Every routine returns a pair of points realizing the distance and a
certified bound on the true value: a lower bound for closest distances, an
upper bound for farthest ones. Closed forms and one-dimensional solves are
exact to rounding; iterative cells stop when the certified bracket is
within `DistanceOptions::tolerance` (relative to the objects' scale).

**Closest distance and points.** Supported for every pair. The distance is
exactly 0 whenever `intersects` says the objects meet, and positive
otherwise.

| closest | `Point` | `AABB` | `Ball` | `Ellipsoid` | `Simplex` |
| --- | --- | --- | --- | --- | --- |
| **`Point`** | direct | clamp to the box | along the center line | projection: 1D secular equation (Newton) | face-enumeration projection |
| **`AABB`** | | per-coordinate interval gaps | clamp the center, then step in by r | GJK + Newton polish | GJK |
| **`Ball`** | | | along the center line | point–ellipsoid from the center, then step in by r | face-enumeration projection of the center, then step in by r |
| **`Ellipsoid`** | | | | GJK + Newton polish | GJK + Newton polish |
| **`Simplex`** | | | | | GJK |

GJK runs on the Minkowski difference using only the two shapes' support
functions; each step also gives a certified lower bound from the current
separating direction. On polytope pairs it ends exactly on the closest faces.
When an ellipsoid is involved, a final Newton pass on the optimality
conditions brings the witness points to full precision
(`DistanceOptions::polish`, on by default). Query-only columns: a `Segment`
uses projection for points and balls and GJK otherwise; a `Halfspace` is one
support-function evaluation against everything.

**Farthest distance and points.** The maximum of the distance over a polytope
is attained at a vertex, so every supported cell reduces to farthest points
from a point.

| farthest | `Point` | `AABB` | `Ball` | `Ellipsoid` | `Simplex` |
| --- | --- | --- | --- | --- | --- |
| **`Point`** | direct | farthest corner, per coordinate | center distance + r | trust-region problem: 1D dual with a certified bound, then Newton | farthest vertex |
| **`AABB`** | | per-coordinate interval ends | farthest corner from the center + r | — (NP-hard in general dimension) | farthest corner from each vertex |
| **`Ball`** | | | center distance + r₁ + r₂ | point–ellipsoid from the center + r | farthest vertex from the center + r |
| **`Ellipsoid`** | | | | — (nonconvex; no robust exact method) | point–ellipsoid from each vertex |
| **`Simplex`** | | | | | farthest pair of vertices |

A `Segment` is a simplex with two vertices; halfspaces are unbounded.
Unsupported pairs do not compile in C++ and raise `TypeError` in Python. The
[references](docs/references.md#closest-and-farthest-distances) explain the
methods and the two exclusions.

**Tree queries.** `tree.closest`, `tree.farthest` and their `_k` and batch
forms search the tree best-first, pruning with certified bounds on each
node, and return exactly what a brute-force loop over the pairwise routine
returns: same objects, distances and points, ties broken by index.

## Node families

Box nodes are exact unions (min/max) and the cheapest to test. Ball and
ellipsoid nodes are fitted around their leaves (by default from all leaves
under the node; `FitMode::from_children` merges child volumes instead, for
O(n) fitting), and every node also keeps its box, which is tested first.
Ellipsoid nodes are refined toward the minimum-volume
([Löwner–John](docs/references.md#minimum-volume-enclosing-ellipsoids))
ellipsoid of their leaves and ball nodes toward the
[smallest enclosing ball](docs/references.md#smallest-enclosing-balls), by
Frank–Wolfe steps on an exact farthest-point oracle (`shape_iterations`,
default 20; 0 gives the cheaper moment-matched / box-centered fits). Either
way each node is then scaled to contain its leaves exactly. Trees of
ellipsoids or balls can be resized cheaply: `tree.rescale(factor)` keeps the
topology and eigendecompositions and refits only the node volumes.

Which family is fastest depends on the data. In our benchmarks box nodes were
usually fastest to query, with ball nodes close behind; ellipsoid nodes bound
anisotropic clusters more tightly but cost more per test. Since all three
return identical results, switching is a one-word change worth measuring.

## Also included

- **Simplicial meshes** (`SimplexMesh`): point location with barycentric
  coordinates, closest boundary point, CG1 finite element evaluation,
  [mesh × ellipsoid](docs/examples/mesh_queries.md) and
  [mesh × mesh](docs/examples/mesh_mesh.md) queries.
- **Supporting cast**: k-nearest-neighbor `KDTree`, axis-alternating
  `geometric_sort`, greedy non-overlapping
  [batch picking](docs/examples/batch_picking.md) for the objects of any tree,
  and box-forest summaries of trees (`tree_cut`, `forest_query`).
- **Optional zero-dependency 2D visualization** (`ellipsoid_tree/plot2d.hpp`):
  SVG and PNG figures of objects, trees, queries, and CG1 fields. Every
  figure in the documentation is drawn with it.

## Quick start

```cpp
#include "ellipsoid_tree/ellipsoid_tree.hpp"
using namespace ellipsoid_tree;

Ellipsoid A{mu_a, Sigma_a}, B{mu_b, Sigma_b};
bool overlap = intersects(A, B);              // optional: intersects(A, B, tau)
DistanceResult d = closest_points(A, B);      // distance, a_point, b_point, certified lower bound

AABBTree tree(family_of_ellipsoids);          // AABBTree<Ellipsoid>; or BallTree, EllipsoidTree
std::vector<int> hits = tree.collisions(some_box);
ObjectDistance near = tree.closest(some_box);  // index, distance, and the two closest points
PairDistance gap = closest_pair(tree, other_tree);  // closest pair between two families
auto batches = pick_batches(tree);

BuildOptions opts;
opts.tau = 2.0;                               // enlarge every ellipsoid at build time
opts.shape_iterations = 0;                    // cheaper build, looser node ellipsoids
EllipsoidTree big(family_of_ellipsoids, opts);
big.rescale(0.5);                             // ... and shrink them again, cheaply
```

```python
import numpy as np
import ellipsoid_tree as et

tree = et.EllipsoidTree.from_ellipsoids(mus, Sigmas)   # mus (n, d), Sigmas (n, d, d)
hits = tree.collisions(et.Ball(np.zeros(d), 0.5))
near = tree.closest(et.Simplex(V))                     # .index, .distance, .query_point, .object_point
batch = tree.point_closest_batch(X)                    # arrays: .index (m,), .distance (m,), .object_point (m, d)
r = et.closest_points(et.Point(p), et.Ellipsoid(mu, Sigma))
pairs = et.collision_pairs(tree, et.AABBTree.from_points(Y))
```

## Installing

**C++** — three equivalent routes, all ending in `target_link_libraries(your_target PRIVATE ellipsoid_tree::ellipsoid_tree)`:

- vendor or FetchContent this repo and `add_subdirectory(ellipsoid_tree)`;
- or install it: `cmake -S . -B build && cmake --install build --prefix <prefix>`,
  then `find_package(ellipsoid_tree REQUIRED)` from any project with `<prefix>` on
  `CMAKE_PREFIX_PATH`;
- or just add `include/` to your include path (header-only; Eigen required).

Eigen is found via `find_package(Eigen3)`, with an automatic pinned download
as fallback when building this repo standalone.

**Python** — `pip install ellipsoid-tree` (or `pip install git+https://github.com/NickAlger/ellipsoid_tree`)
builds the `ellipsoid_tree` module via scikit-build-core; points are rows (`(n, d)`
arrays, scipy-style), and figures render inline in Jupyter. You pick the tree type
by its class and the leaf type by what you pass in
(`et.EllipsoidTree([et.Simplex(V0), ...])`, `et.BallTree.from_points(X)`,
`et.AABBTree.from_ellipsoids(mus, Sigmas, tau=2.0)`); every C++ query above has
the same name in Python. Alternatively,
build the module without pip via
`cmake -B build -DELLIPSOID_TREE_BUILD_PYTHON=ON && cmake --build build --target ellipsoid_tree_python`.
For a worked walkthrough, see the [Python quickstart notebook](examples/python_batch_picking.ipynb).

## Compile-time and memory

ellipsoid_tree is header-only but includes Eigen, so every translation unit that
includes an ellipsoid_tree header pays Eigen's compile cost — roughly 1.5 s and ~180 MB
of RAM per file (a precompiled header cuts that to ~0.2 s and ~125 MB). This is
normal for an Eigen-based library, but it adds up if you include ellipsoid_tree in many
files. On a memory-limited machine, don't over-parallelize the build: keep at
least ~1 GB of RAM per compile job (for example `cmake --build . -j N` with N no
larger than your RAM in GB), or set up a precompiled header on your side.

## Examples ("show, don't tell")

Every page in [`docs/examples/`](docs/README.md) is a complete program, its
actual output, and the figures it draws, which are regenerated from the code by
`docs/generate_examples.py` and checked in CI:

- [Pairwise intersection tests, visually](docs/examples/intersections_gallery.md)
- [Which points of a cloud does an ellipsoid cover?](docs/examples/point_cloud.md)
- [EllipsoidTree: spatial queries against a family of ellipsoids](docs/examples/ellipsoid_tree_queries.md)
- [Closest and farthest objects: distance queries against a tree](docs/examples/distance_queries.md)
- [Batch picking](docs/examples/batch_picking.md)
- [SimplexMesh: location, closest points, mesh × ellipsoid](docs/examples/mesh_queries.md)
- [Mesh vs mesh cell pairs](docs/examples/mesh_mesh.md)
- [KDTree nearest neighbors and its partition](docs/examples/kdtree_knn.md)
- [Rendering a CG1 finite element field](docs/examples/cg1_field.md)

From **Python**: [non-overlapping ellipsoid batches, in a Jupyter notebook](examples/python_batch_picking.ipynb) — the batch-picking example via the bindings, with figures rendered inline (GitHub renders the executed notebook).

## Building and testing

Header-only: add `include/` to your include path. To run the tests and
examples:

```sh
cmake -S . -B build && cmake --build build -j $(nproc) && ctest --test-dir build
python3 docs/generate_examples.py   # regenerate the example documentation
```

## References and acknowledgements

ellipsoid_tree grew out of the point-spread-function probing developed in N. Alger,
T. Hartland, N. Petra, and O. Ghattas, *Point spread function approximation of
high-rank Hessians with locally supported nonnegative integral kernels*, SIAM
Journal on Scientific Computing 46(3), 2024, A1658–A1689 — the origin of the
non-overlapping ellipsoid batch-picking problem.

Key references for what the library computes are below. The full list, with
notes on how the methods here relate to and differ from each, is in
[docs/references.md](docs/references.md).

- **Bounding volume hierarchies.** C. Ericson, *Real-Time Collision
  Detection*, Morgan Kaufmann, 2004. G. van den Bergen, *Efficient collision
  detection of complex deformable models using AABB trees*, Journal of
  Graphics Tools 2(4), 1997.
- **Ball trees.** S. M. Omohundro, *Five balltree construction algorithms*,
  ICSI Technical Report TR-89-063, 1989.
- **Ellipsoid trees.** S. Liu, C. C. L. Wang, K.-C. Hui, X. Jin, and H. Zhao,
  *Ellipsoid-tree construction for solid objects*, ACM Symposium on Solid and
  Physical Modeling, 2007. E. Rimon and S. P. Boyd, *Obstacle collision
  detection using best ellipsoid fit*, Journal of Intelligent and Robotic
  Systems 18(2), 1997.
- **Tree-against-tree (dual-tree) descent.** A. W. Appel, *An efficient
  program for many-body simulation*, SIAM Journal on Scientific and
  Statistical Computing 6(1), 1985. A. G. Gray and A. W. Moore, *'N-body'
  problems in statistical learning*, NIPS 13, 2000.
- **Ellipsoid–ellipsoid overlap.** I. Gilitschenski and U. D. Hanebeck, *A
  direct method for checking overlap of two hyperellipsoids*, Sensor Data
  Fusion: Trends, Solutions, Applications, 2014.
- **Minimum-volume (Löwner–John) ellipsoids**, for ellipsoid nodes. S. Boyd
  and L. Vandenberghe, *Convex Optimization*, Cambridge, 2004, §8.4.1. L. G.
  Khachiyan, *Rounding of polytopes in the real number model of computation*,
  Mathematics of Operations Research 21(2), 1996. M. J. Todd and E. A.
  Yıldırım, *On Khachiyan's algorithm for the computation of minimum-volume
  enclosing ellipsoids*, Discrete Applied Mathematics 155(13), 2007.
- **Smallest enclosing balls**, for ball nodes. M. Bădoiu and K. L. Clarkson,
  *Optimal core-sets for balls*, Computational Geometry 40(1), 2008. E. A. Yıldırım,
  *Two algorithms for the minimum enclosing ball problem*, SIAM Journal on
  Optimization 19(3), 2008.
- **Distances between convex objects.** E. G. Gilbert, D. W. Johnson, and S.
  S. Keerthi, *A fast procedure for computing the distance between complex
  objects in three-dimensional space*, IEEE Journal on Robotics and
  Automation 4(2), 1988.
- **Nearest-object search.** G. R. Hjaltason and H. Samet, *Distance browsing
  in spatial databases*, ACM Transactions on Database Systems 24(2), 1999.
  J. H. Friedman, J. L. Bentley, and R. A. Finkel, *An algorithm for finding
  best matches in logarithmic expected time*, ACM Transactions on
  Mathematical Software 3(3), 1977 (k-d trees).

Built with [Eigen](https://eigen.tuxfamily.org) for linear algebra;
[stb_image_write](https://github.com/nothings/stb) (public domain) for PNG
encoding; [doctest](https://github.com/doctest/doctest) for testing;
[doxygen-awesome-css](https://github.com/jothepro/doxygen-awesome-css) for the
API-reference theme.

MIT license.
