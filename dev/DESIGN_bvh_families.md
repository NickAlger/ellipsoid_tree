# ellipsoid_tree: bounding volume hierarchies design

2026-12-07 · Nick Alger

Live, commentable version: https://claude.ai/artifact/29pBiD7sAqdf6vmmVjJG4J

## Summary

ellipsoid_tree becomes a family of bounding volume hierarchies (BVHs): `AABBTree`, `BallTree` and `EllipsoidTree`, named by the shape of their internal nodes and generic over the leaf object type. All three share one heap-layout topology and one set of traversal algorithms; only the per-node data differs. This is a breaking release.

**Goals**

- Trees whose internal nodes are balls or ellipsoids, alongside axis-aligned boxes.
- Names that match the literature: a tree is named by its node volume, not by its leaves.
- A uniform data structure. Adding a node family means implementing a fixed, small interface; traversal code is untouched.
- Pruning never changes answers: tree queries return exactly what brute force over the same exact tests returns.
- Every (node family, leaf type) combination usable from both C++ and Python.
- Ellipsoid sizes cheap to retune: rescaling a tree reuses its topology and precomputed data.

**Non-goals for this release** (see Deferred, at the end)

- Trees whose nodes mix volume types.
- Oriented boxes, k-DOPs or simplices as node volumes.
- Single or lower precision, GPU execution, compile-time dimension.
- Incremental updates when leaf objects move.

## Naming

Trees are named by node volume and take the leaf type as a template parameter, following the literature (AABB tree, ball tree, ellipsoid tree, OBB tree). The general structure is a bounding volume hierarchy; the objects at the leaves are not part of the tree's name.

| Current | New | Notes |
| --- | --- | --- |
| `Box` | `AABB` | Leaves room for oriented boxes later. `bounding_box(X)` returns an `AABB`. |
| raw `Eigen::VectorXd` as a point | `Point` | A real leaf type with its own cells. Point trees store coordinates packed, one column per point. Tree queries also accept a raw Eigen vector as a point; `intersects` takes `Point`. |
| `AABBTree` (raw, over leaf boxes) | `BVH<Volume>` | Topology plus node volumes, no leaf objects. `BVH<AABB>` replaces today's class. |
| `BoxTree` | `AABBTree<AABB>` | |
| `BallTree` | `AABBTree<Ball>` | A point cloud becomes `BallTree<Point>` or `AABBTree<Point>`, not zero-radius balls. |
| `EllipsoidTree` | `AABBTree<Ellipsoid>` | |
| `SimplexTree` | `AABBTree<Simplex>` | `SimplexMesh` holds `AABBTree<Simplex>` trees. |
| (new) | `BallTree<Leaf>`, `EllipsoidTree<Leaf>` | Leaf is one of `Point`, `AABB`, `Ball`, `Ellipsoid`, `Simplex`. |
| `pick_ellipsoid_batches` | `pick_batches` | Works for every tree type; see Batch picking. |
| `KDTree`, `SimplexMesh` | unchanged | Already conventional. |

`AABBTree`, `BallTree` and `EllipsoidTree` are real class templates (thin classes over a shared implementation), not template aliases. C++17 class template argument deduction then works: `EllipsoidTree tree(simplices);` deduces `EllipsoidTree<Simplex>`, and the explicit spelling stays available.

Function names keep their current meaning: `intersects`, `collisions`, `collisions_batch`, `collision_pairs`, `self_collision_pairs`, `tree_cut`, `forest_query`. The `Ellipsoid` type changes meaning (it no longer takes a scale at call time); see Ellipsoid scale.

## Data structure

A BVH over objects O₁, …, Oₙ is a topology plus a volume assignment. Every tree type has the same topology arrays; the node families differ only in the per-node volume columns.

```
 Topology (shared by every tree type)        Per-node volume columns (one column per node b)
 heap layout: children of b are 2b+1, 2b+2
                                             AABBTree       lo, hi (the AABB is the volume)   2d doubles
                 (0)                         BallTree       center, radius + AABB lo, hi      3d + 1 doubles
               /     \             ──────►   EllipsoidTree  center, Q, Λ + AABB lo, hi        d² + 4d doubles
            (1)       (2)
           /   \     /   \
         (3)  (4)  (5)  (6)
          :    :    :    :      π (leaf node → object index)
          O₂   O₀   O₃   O₁
```

**Topology** carries no geometry:

- A full binary tree with n leaves in implicit heap layout: 2n − 1 nodes, node b has children 2b + 1 and 2b + 2, every level full except the last, which fills left to right.
- A permutation π from leaf nodes to object indices. Equivalently, node b owns a contiguous range of the permuted objects.

**Volume assignment**: every node b holds a volume V_b from a fixed family 𝒱, and an axis-aligned box A_b, such that

```latex
V_b \cap A_b \;\supseteq\; \bigcup_{i \,\in\, \mathrm{leaves}(b)} O_i
```

This containment invariant is the only property correctness depends on. Fit quality affects how much is pruned, never what is returned.

**Storage** is one column per node, like today's `lo_` and `hi_` matrices (sizes in doubles, d = dimension):

| Family | Volume columns | AABB columns | Per node | d = 3 |
| --- | --- | --- | --- | --- |
| `AABBTree` | none (the AABB is the volume) | lo, hi | 2d | 6 |
| `BallTree` | center (d), radius (1) | lo, hi | 3d + 1 | 10 |
| `EllipsoidTree` | center (d), eigenvectors Q (d²), eigenvalues Λ (d) | lo, hi | d² + 4d | 21 |

Node ellipsoids are stored in principal axes, Σ = Q Λ Qᵀ, because the fit produces that form and every ellipsoid test uses it. Leaf objects are stored as today (one struct per object), except points, which are packed into a (d, n) matrix. Optional per-leaf precomputed data is described under Precomputed data.

## Volume family interface

A node family is defined by six operations. The traversal algorithms call only these; everything AABB-specific in today's `AABBTree` (min/max fits, longest-extent heuristics, interval overlap) becomes the AABB family's implementation of them.

| Operation | Meaning | Used by |
| --- | --- | --- |
| `bound(leaf)` | volume containing one leaf object | build (leaf nodes) |
| `merge(V, V′)` | volume containing V ∪ V′ | build, from-children mode |
| `fit(leaves)` | volume containing a set of leaf objects | build, from-leaves mode |
| `disjoint(query, V)` | true only if query ∩ V is certainly empty | single-tree search |
| `disjoint(V, W)` | true only if V ∩ W is certainly empty, W from any family | tree-vs-tree descent |
| `measure(V)` | size, comparable across families | descent choice, tree cut |

**Soundness, not exactness.** The two `disjoint` tests may answer "might intersect" when the sets are disjoint, but must never answer "disjoint" when they meet. A cheap sufficient test is therefore always allowed; it costs extra recursion, never a wrong result. Exact tests are reserved for the leaf (narrow-phase) verdict.

**AABB screening on every node.** Each node test runs the AABB test on A_b first, O(d), and calls the family test only on survivors. For the AABB family the two are the same test, run once. Leaf objects also carry their AABB, so leaf-pair and query-leaf checks are screened the same way before the narrow-phase test.

**Cells needed.** Query × volume and volume × volume cells for the AABB, ball and ellipsoid families already exist in the intersection table. The only new mathematics is the containment step inside `fit` and `merge`, covered under Build.

## Build

A build makes two independent decisions: how to partition the objects (the topology) and how to fit a volume to each node. The partition depends only on object centers, so every family, and every ellipsoid scale, gets the same topology from the same input.

### Partition

1. Each object gets a key point, its center `center(object)`: the point itself, the box center, the ball center, μ for an ellipsoid, the vertex centroid for a simplex. The same function gives the default anchors for batch picking.
2. At each node, split along the axis where the node's keys spread the most, at the position given by `heap_left_size`, after sorting the node's range by that coordinate.

This matches today's rule except that the axis comes from the spread of key points rather than from the node box, which includes object extents. The change is what makes the topology independent of family and of scale. Build cost stays O(n log² n) for the sorts.

### Fit modes

Leaf nodes always get `bound(object)`. Internal nodes are filled in one of two ways, chosen by `BuildOptions::fit`:

| Mode | Internal node volume | Cost of the fits | Default |
| --- | --- | --- | --- |
| `FitMode::from_leaves` | `fit(all leaves under the node)` | O(n log n) leaf containment checks | yes |
| `FitMode::from_children` | `merge(left child, right child)`, computed by sweeping node indices from 2n − 2 down to 0 | O(n) merges | no |

Node AABBs are computed by min/max in both modes, which is exact either way. From-leaves mode gives tighter balls and ellipsoids at a log-factor higher build cost.

### Ball fits

- `merge`: the smallest ball containing two balls, closed form.
- `fit`, baseline (`shape_iterations = 0`): center = center of the node's AABB; radius = the largest farthest-point distance from that center over the node's leaves (table below).
- `fit`, refined (`shape_iterations > 0`, default 20): Frank–Wolfe with away steps on the dual of the minimum enclosing ball problem (Yildirim 2008, Algorithm 2). The dual variable is a discrete measure on points of the leaves, started at the point farthest from the box center. Each step either moves weight toward the farthest point of the leaves from the current center (the exact farthest-point oracle, so ball and ellipsoid leaves count as whole sets, not samples), or away from the nearest atom, with exact line searches. It converges to the smallest enclosing ball. The best center seen is kept only if its certified radius beats the baseline, so refinement never makes a node larger.

### Ellipsoid fits

1. **Center and shape by moment matching.** Treat each leaf as the uniform distribution on its set, with mean mᵢ and covariance Sᵢ, weight 1 per leaf. The node shape is the covariance of the mixture, C = mean of Sᵢ + covariance of the mᵢ; the center c is the mean of the mᵢ. Leaf covariances: point 0; ball r²/(d+2) I; ellipsoid Σ/(d+2); AABB diag(wₖ²/12); simplex with K vertices, (Σvᵢvᵢᵀ + ssᵀ)/(K(K+1)) − mmᵀ, with s the vertex sum and m the centroid.
2. **Regularize.** C ← C + δ (tr C / d) I, with `BuildOptions::shape_regularization` δ = 1e-6 by default. This handles clusters that lie in a lower-dimensional flat (surface meshes, coplanar points), whose covariance is singular, and caps the node's condition number near 1/δ.
3. **Refine** (`shape_iterations > 0`, default 20). Moment matching is cheap but can be loose (up to ~35% extra area in the 2D example). The tight fit is the Löwner–John ellipsoid, the minimum-volume ellipsoid containing the leaves; for ellipsoid leaves it is the SDP of Boyd & Vandenberghe, *Convex Optimization*, §8.4.1. Rather than an SDP solver, the build runs Khachiyan's algorithm with away steps (Todd & Yildirim 2007), which is Frank–Wolfe on the dual: a discrete measure on points of the leaves, started at their 2d extreme points along the moment-matched axes (Kumar & Yildirim 2005). C is the measure's covariance; each step moves weight toward the leaf point farthest in the C⁻¹ metric (the exact oracle of the table below), or away from the nearest atom, with closed-form line searches. Steps are O(n_leaves) cheap bounds plus a few exact oracle calls. The shape of smallest scaled volume seen, moment matching included, is kept. In tests against the SDP solved by Clarabel (`dev/reference_fits.py`), 30 steps land within a few percent of the optimal volume and a few thousand within 0.5%; 20 steps typically land within 1–3%.
4. **Eigendecompose** C = Q Λ Qᵀ. This is the node's stored shape.
5. **Scale.** s² = the largest value of (x − c)ᵀ C⁻¹ (x − c) over all points x of the node's leaves (table below). The node ellipsoid is {x : (x − c)ᵀ C⁻¹ (x − c) ≤ s²}, stored as Λ ← s² Λ. This certified scale is what guarantees containment; refinement only chooses c and C.

`merge` uses the same steps with the two child ellipsoids as the leaves, weighted by their leaf counts.

**Build cost of refinement** (20000 thin 3D ellipsoids, one thread, from-leaves): EllipsoidTree build 0.47 s → 2.5 s at 20 steps; BallTree 0.16 s → 0.55 s. Query time drops 5–15% on the workloads tried; the gain is largest where moment matching is loose (clusters of differently oriented or unevenly spread leaves). `shape_iterations = 0` restores the cheap build.

### Containment oracles

The scale step needs, for each leaf type, the farthest point of the leaf from the node center in the node's metric: Euclidean for balls, C⁻¹ for ellipsoids. "Exact" means the true maximum up to rounding; "bound" means a cheap upper bound, which keeps containment but loosens the fit.

| Leaf | Ball node (Euclidean) | Ellipsoid node (C⁻¹ metric) |
| --- | --- | --- |
| `Point` | exact, direct | exact, direct |
| `AABB` | exact: farthest corner, per coordinate | exact by corner enumeration for d ≤ 8; above that, the bound ‖W(m − c)‖ + Σₖ hₖ‖W eₖ‖ with W = C^(−1/2), h the half-widths |
| `Ball` | exact: ‖cᵢ − c‖ + rᵢ | exact: one 1D secular equation in C's eigenbasis |
| `Ellipsoid` | exact: one 1D secular equation in the leaf's eigenbasis | exact: one d × d symmetric eigensolve of Σᵢ^(1/2) C⁻¹ Σᵢ^(1/2), then a secular equation |
| `Simplex` | exact: max over vertices | exact: max over vertices |

The ellipsoid-in-ellipsoid case is the expensive one: an O(d³) eigensolve per (leaf, ancestor) pair in from-leaves mode, and per (child, parent) pair in from-children mode. For d = 2 or 3 this is cheap; in higher dimension from-children mode is the fast option.

## Queries

The query algorithms are written once, against the family interface, and work for every family and every pair of families.

**Single-tree search** (`collisions`, `collisions_batch`, `first_collision`): depth-first from the root. At node b, skip the subtree if `disjoint(query, A_b)` or `disjoint(query, V_b)`; at a leaf, run the exact narrow-phase test between the query and the object. Visitors keep today's early-exit contract.

**Tree-vs-tree descent** (`collision_pairs(T1, T2)`, `self_collision_pairs`): a stack of node pairs (a, b), starting at (root, root). Skip a pair if the AABBs are disjoint or `disjoint(V_a, W_b)`. If both are leaves, run the narrow-phase test on the two objects; otherwise split the node with the larger `measure` (ties split the first tree's node). The self variant keeps today's (L, L), (R, R), (L, R) expansion of diagonal pairs, so each unordered pair is visited once. T1 and T2 may differ in both node family and leaf type.

**Size measure.** The descent compares sizes across families, so `measure` must mean the same thing for each. It is the mean width (the average over directions of the width of the set), which for boxes is proportional to today's sum of extents:

| Family | measure(V) |
| --- | --- |
| AABB with side lengths a₁…a_d | c_d · Σ aₖ, where c_d = Γ(d/2) / (√π Γ((d+1)/2)) (2/π in 2D, 1/2 in 3D) |
| Ball of radius r | 2r |
| Ellipsoid with eigenvalues λₖ | 2 √(Σ λₖ / d), an upper bound on mean width that is exact for balls |

A ball or ellipsoid node is also bounded by its AABB, so its measure is the smaller of the two values.

**Tree cut and box forest.** `tree_cut` becomes generic over families: it refines by `measure` and emits each cut node's AABB, so `BoxForest` and `forest_query` keep their current format for every tree type. `plot2d` draws each node's volume (box, circle or ellipse) and can optionally draw its AABB.

## Batch picking

`pick_batches(tree, anchors, max_batches)` partitions the leaf objects of any tree into batches of mutually non-intersecting objects. It replaces `pick_ellipsoid_batches`.

- **Shapes decide feasibility.** Which objects may share a batch comes only from the overlap graph of `self_collision_pairs`, which uses the exact narrow-phase tests.
- **Anchors decide order.** Each round sorts the unbatched objects by the distance from their anchor point to the nearest anchor already picked, farthest first, then adds objects greedily. This spreads each batch through the domain; anchors never change which batchings are valid.
- **Default anchors** are `center(object)`, defined for every leaf type. Callers may pass their own as a (d, n) matrix, one column per object. In the point-spread-function application the anchor is the impulse's source point, which need not be the ellipsoid's center.
- **Return value:** a list of batches, each a list of object indices in the order the objects were given to the tree build, the same indices that `object(i)` and `collisions` use.

## Shared test kernels

Each intersection cell is implemented once, as a kernel that works on views (Eigen `Ref`/`Map`) into packed storage. Public `intersects(A, B)` overloads are thin wrappers that build views and any derived data, then call the kernel. Trees call the same kernels on their packed columns, so node tests never construct owning structs or allocate.

**Consequence: trees match brute force exactly.** A tree's narrow-phase verdict comes from the same kernel, fed with data computed by the same routine (for example the same eigendecomposition function), as the public `intersects`. Together with node padding (see Floating point) this means `tree.collisions(q)` returns exactly the set of i with `intersects(q, object(i))`, bit for bit. Today this can differ near tangency, because `EllipsoidTree` uses a stored Σ⁻¹ while `intersects` uses an LDLT solve. Screening (AABB checks) lives outside the kernels, so a kernel's answer does not depend on whether it was screened.

**Balls get their own kernels.** Ball cells never route through the ellipsoid code:

| Cell | Kernel | Cost |
| --- | --- | --- |
| ball ∩ ball | center distance vs sum of radii | O(d) |
| ball ∩ point, AABB, halfspace, segment | closed form | O(d) |
| ball ∩ simplex | Euclidean closest point by face enumeration | O(2^K) small solves |
| ball ∩ ellipsoid | Euclidean distance from the ball center to the ellipsoid: a 1D secular equation in the ellipsoid's eigenbasis | O(d²) with the eigenbasis given |
| ellipsoid ∩ ellipsoid | Gilitschenski–Hanebeck: a d × d symmetric eigensolve of Σ_B^(−1/2) Σ_A Σ_B^(−1/2), then a 1D minimization | O(d³) per pair |

The ball–ellipsoid kernel replaces today's route through the generalized eigensolver.

**Screening ladder for ellipsoid pairs** (node tests only, where a sound partial test is enough):

1. AABB overlap, O(d).
2. Separating hyperplane along the center line: with u = μ_B − μ_A, the pair is disjoint if ‖u‖² > √(uᵀΣ_A u) + √(uᵀΣ_B u). O(d²).
3. The full Gilitschenski–Hanebeck test.

**Prepared queries.** Data a query needs repeatedly (its AABB, its eigendecomposition, its Σ⁻¹) is computed once per query, internally, as today's node predicates already do.

## Ellipsoid scale

An `Ellipsoid` is the set {x : (x − μ)ᵀ Σ⁻¹ (x − μ) ≤ 1}. A tree has no scale after it is built: its leaves are exactly the sets it indexes, and its queries take no τ.

**Today**, every function taking an ellipsoid also takes τ at call time. `EllipsoidTree` fixes τ at build and sizes its leaf boxes for it. Queries at a smaller τ are allowed but prune less; a larger τ throws until `rebuild(new_tau)`; a query ellipsoid always shares the tree's τ; `collision_pairs` folds each tree's τ into its covariances.

**New rules**

- `intersects` keeps an optional trailing `tau = 1.0`. When both arguments are ellipsoids, both are scaled by τ, implemented by dividing the center offset by τ (no matrix copies).
- `scaled(E, tau)` returns the ellipsoid with Σ τ².
- Trees with ellipsoid or ball leaves accept `BuildOptions::tau` (default 1.0), applied once to every leaf at build: Σ ← τ² Σ, r ← τ r. `object(i)` returns the scaled leaf.
- Queries carry no τ. To query at another scale, pass `scaled(q, tau)`.
- `tree.rescale(factor)` scales every leaf about its own center by `factor`. The topology is reused (it depends only on centers), precomputed eigendecompositions are reused (Q unchanged, Λ ← factor² Λ), and only the node volumes and AABBs are refit. No sorting and no leaf eigensolves. It is defined for trees with ellipsoid or ball leaves.

The workflow of tuning ellipsoid sizes becomes: build once, then repeat rescale, `self_collision_pairs`, batch picking. Removed with this change: the smaller-τ-without-rebuild rule, `rebuild(new_tau)`, τ arguments on tree queries, and τ folding in `collision_pairs`.

## Floating point

Every volume used only to prune is padded by a small relative amount; final verdicts are never padded. Padding a pruning volume can only cause an extra recursion, never a false collision, because the exact narrow-phase test still decides every reported pair. It guards against rounding in a fit that would otherwise prune a pair the narrow test reports as touching.

**What is padded:** node volumes, node AABBs, leaf screening AABBs, and the screening volumes derived from a query (for example a query ellipsoid's AABB). **Not padded:** leaf objects and the narrow-phase test, which keep the library's closed-set semantics (touching counts as intersecting) with no tolerance added.

**Amount.** For each padded volume, the reference length is L = ‖center‖∞ + R, where R is the volume's size (largest box half-width, ball radius, or largest ellipsoid semi-axis). The padding is δ = ε L.

- L grows with the coordinates' magnitude because rounding error does. A tiny object far from the origin is padded more than the same object near it.
- Scaling all coordinates (a change of units) scales L, and so δ, by the same factor: results are identical in meters or millimeters.
- Default ε = √(machine epsilon) of the scalar type, `BuildOptions::relative_padding`. For double that is about 1.5e-8. Fits involving eigensolves on elongated shapes can lose far more than one rounding unit; √eps leaves margin for that at negligible pruning cost.
- Setting ε = 0 disables padding. Trees then may miss exactly tangent pairs that brute force reports.

**Example scales.** An ice-sheet model of Antarctica in meters has coordinates up to about 3×10⁶, so δ is about 4.5 cm on nodes that are kilometers wide. A model in small units scales down in proportion.

**How each family is padded**

- AABB: lo − δ, hi + δ in every coordinate.
- Ball: r + δ.
- Ellipsoid: Σ′ = (1 + p) Σ + (1 + 1/p) δ² I with p = δ / √λ_max. This ellipsoid contains the original enlarged by δ in every direction, so nodes stay ellipsoids; long axes grow by about δ.

**Lower precision.** Because ε is derived from the scalar type, single precision would get about 3.5e-4 and half precision about 0.03 without a new decision. Lower precision itself is out of scope for this release.

## Precomputed data and build options

Per-leaf data that speeds up tests is owned by the tree, not by the objects, and is on by default (`BuildOptions::precompute = true`). Objects stay plain data; what is worth precomputing depends on how the tree uses them; and tree-vs-tree descents get it for both sides.

| Leaf | Precomputed | Doubles per leaf (d = 3) | Used by |
| --- | --- | --- | --- |
| `Ellipsoid` | eigendecomposition Q, Λ of Σ (gives Σ⁻¹, Σ^(±1/2), λ_max) | d² + d = 12 | every ellipsoid kernel, containment oracles, `rescale` |
| `Simplex` | affine-coordinate map (A, b) | K d + K = 16 for a tetrahedron | point location, segment tests |
| `Point`, `AABB`, `Ball` | nothing | 0 | |

With `precompute = false`, the same data is computed per test by the same routine, so answers do not change; only time and memory do. Leaf AABBs (2d doubles) are always stored. Node volumes always store their own representation (for ellipsoid nodes, Q and Λ), which is not optional.

**All build options** live in one `BuildOptions` struct in C++ and as keyword arguments in Python:

| Option | Default | Meaning |
| --- | --- | --- |
| `fit` | `from_leaves` | how internal node volumes are fitted (see Build) |
| `relative_padding` | √(machine epsilon) | ε for padding pruning volumes; 0 disables |
| `precompute` | true | store per-leaf precomputed data |
| `tau` | 1.0 | scale applied to ellipsoid and ball leaves at build |
| `shape_regularization` | 1e-6 | δ for ellipsoid node shapes |
| `shape_iterations` | 20 | refinement steps toward the smallest enclosing ball / minimum-volume ellipsoid; 0 = cheapest build |
| `num_threads` | 0 (all) | threads for precomputation and fitting |

## Python API

The user chooses the tree type by naming its class, exactly as in C++; nothing picks a tree type automatically. Every (node family, leaf type) combination is available.

- **Three tree classes:** `et.AABBTree`, `et.BallTree`, `et.EllipsoidTree`.
- **Leaf type from the data, never guessed.** A list of typed objects is unambiguous: `et.EllipsoidTree([et.Simplex(V0), ...])`. Raw arrays go through class methods named by leaf type, so the call states both choices:
  - `from_points(X)` with X of shape (n, d)
  - `from_boxes(lo, hi)`
  - `from_balls(centers, radii)`
  - `from_ellipsoids(mus, Sigmas)`
  - `from_mesh(vertices, cells)`
- **Build options** are keyword arguments with the C++ names and defaults: `et.EllipsoidTree.from_ellipsoids(mus, Sigmas, tau=2.0, fit="from_children")`.
- **Concrete classes.** Each public class has five compiled subclasses, one per leaf type. `isinstance(t, et.EllipsoidTree)` is true for all of them, and `repr` shows both choices, e.g. `EllipsoidTree[Simplex](n=10000, dim=3)`.
- **`et.collision_pairs(A, B)`** accepts any two trees. Overload resolution is grouped by tree class first, so lookup stays fast.
- Points remain rows at the Python boundary, as today.

**Compile cost.** 15 tree types give 225 ordered tree-vs-tree combinations, of which about 120 need their own instantiation (the rest swap argument order). The bindings are split into one translation unit per tree type and one per pair of tree classes, so they compile in parallel and no single file is large. Wheels grow accordingly.

## Testing

- **Containment invariant:** for every tree type and fit mode, every leaf object lies inside its ancestors' volumes and AABBs (checked by the exact oracles and by sampling points of each leaf).
- **Exact agreement with brute force:** with default padding, every query and pair result equals brute force over `intersects`, asserted as set equality, including constructed tangent cases.
- **Padding off:** with ε = 0, results equal brute force on inputs generated with a margin away from tangency.
- **Rescale:** `rescale(f)` gives the same results as a fresh build with τ multiplied by f.
- **Cross-family descent:** `collision_pairs` over all 15 × 15 tree-type pairs on small random families.
- **Python:** the same brute-force checks through the bindings for every class and `from_*` method.

Existing tests move to the new names first, unchanged in substance, so behavior parity is checked before new families are added. Tests use doctest's templated test cases to cover every combination.

## Migration

This is a breaking release, numbered 0.4.0. The changelog gets a migration table (old name, new name, notes) built from the Naming section, plus the τ changes: `tree.collisions(q, tau)` becomes a query with `scaled(q, tau)` against a tree built (or rescaled) to the scale you want.

## Implementation plan

1. Kernel layer and renames: shared kernels on views, `AABB`, `Point`, new `Ellipsoid` scale semantics. Existing tests pass under the new names.
2. `BVH<Volume>` with the topology/volume split, the family interface, `BuildOptions`, padding, and the AABB family. Results match today's trees.
3. Ball family: fits, merges, oracles, ball kernels.
4. Ellipsoid family: moment-matched fits, oracles, precomputed eigendecompositions, `rescale`, the ellipsoid screening ladder.
5. Cross-family descent with the mean-width measure; generic `tree_cut`, `forest_query`, `plot2d`.
6. Python bindings, regenerated examples and notebook, changelog, version bump to 0.4.0.

## Deferred

- Mixed-volume trees, oriented boxes, k-DOPs.
- Single and lower precision, GPU execution, compile-time dimension (`Dim` = 2, 3 or dynamic).
- Refitting after leaf objects move (from-children mode already makes an O(n) refit natural).
- A principal-axis split rule, which may suit ellipsoid trees.
- Parallel fitting by tree level.
- Refining ball node centers with a few Bădoiu–Clarkson iterations, if ball trees turn out to need tighter fits than the AABB center gives.
