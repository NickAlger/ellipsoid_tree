# ellipsoid_tree: closest and farthest distance queries (design addendum)

2026-12-07 · Nick Alger

Addendum to [DESIGN_bvh_families.md](DESIGN_bvh_families.md). Status: approved 2026-12-07 and implemented for 0.4.0 (decisions: default tolerance 1e-12; ships in 0.4.0 on `bvh-families`; `closest_k` / `farthest_k`).

## Summary

Add distance queries alongside the intersection queries: for two objects, and for a query against a tree, find the **closest** and the **farthest** pair of points, with the distance between them. Every query returns the same three things: which object (for tree queries), the distance, and a pair of points that realizes it.

**Goals**

- Closest distance and closest points for every pair of shapes.
- Farthest distance and farthest points for every pair except box–ellipsoid and ellipsoid–ellipsoid, and except halfspace queries (unbounded).
- Tree queries return exactly what a brute-force loop over the same pairwise routine returns: same object, same distance, same points. This extends the existing guarantee for intersections.
- Every distance comes with a certified bound on the other side (a lower bound for closest, an upper bound for farthest), so the user can see how accurate it is.
- Closest distance is exactly 0 whenever `intersects` says the two objects meet, so the two kinds of query never disagree.
- One function per query and one fixed result type; options never change the return type.
- Usable from C++ and Python for every tree family and leaf type.

**Non-goals for now** (see Deferred)

- Farthest distance for box–ellipsoid and ellipsoid–ellipsoid pairs.
- Signed distance or penetration depth for overlapping objects.
- Hausdorff distance and "all objects within distance r".
- Distances in a metric other than the Euclidean one (for example the smallest scale τ at which a leaf touches the query).

## Definitions

For closed convex sets A and B in R^d:

- **Closest distance** d(A, B) = min ‖x − y‖ over x ∈ A, y ∈ B. It is 0 when A and B meet.
- **Farthest distance** D(A, B) = max ‖x − y‖ over x ∈ A, y ∈ B.
- A **witness pair** is a pair (x, y) with x ∈ A, y ∈ B attaining the distance.

**Uniqueness.** The closest witness pair need not be unique (two boxes with facing parallel sides), but two things are:

- The distance d(A, B).
- The separation vector x − y. It is the minimum-norm point of the Minkowski difference A − B, which is convex, and the Euclidean norm is strictly convex.

The set of closest witness pairs is convex (the minimum level set of a convex function), and any pair in it differs from any other only by a common translation along the contact. The routines return one of them. Which one may jump under tiny perturbations when the contact is degenerate (parallel faces); this is ill-conditioning of the problem, not of the algorithm, and is documented.

Farthest witness pairs can also be non-unique (opposite corners of two aligned squares), with no uniqueness of the separation vector. Any one is returned.

**Overlap.** When A and B meet, the distance is 0 and the witness pair is a common point, returned as x and y with ‖x − y‖ within tolerance (normally equal). It is not meaningful as a "closest point" and is documented as "a point in both".

## Coverage

Query types: the five leaf types plus the query-only `Segment` and `Halfspace`. Leaf types: `Point`, `AABB`, `Ball`, `Ellipsoid`, `Simplex`.

**Closest distance and points:** all pairs.

**Farthest distance and points:**

| Query \ Leaf | Point | AABB | Ball | Ellipsoid | Simplex |
| --- | --- | --- | --- | --- | --- |
| Point | ✓ | ✓ | ✓ | ✓ | ✓ |
| AABB | ✓ | ✓ | ✓ | — | ✓ |
| Ball | ✓ | ✓ | ✓ | ✓ | ✓ |
| Ellipsoid | ✓ | — | ✓ | — | ✓ |
| Simplex, Segment | ✓ | ✓ | ✓ | ✓ | ✓ |
| Halfspace | — | — | — | — | — |

The table is symmetric for the pairwise functions. The excluded pairs:

- **Box–ellipsoid.** The farthest point lies at one of the box's 2^d corners, and choosing it is NP-hard in general dimension (it contains maximizing a convex quadratic over the hypercube).
- **Ellipsoid–ellipsoid.** Maximizing ‖x − y‖ over two ellipsoids is a nonconvex problem with two ball constraints. Its SDP relaxation is not guaranteed tight, and there is no known robust exact method in general dimension.
- **Halfspace.** Unbounded: the farthest distance is infinite.

An excluded combination is a compile-time error in C++ (a `static_assert` naming the pair and the reason) and a `TypeError` in Python. For trees, only the (query, leaf) pair matters: node families need only upper bounds, which exist for every node family.

## Pairwise kernels

### Closest distance

**Closed forms and one-dimensional solves.** These are exact up to rounding:

| Pair | Method |
| --- | --- |
| point–point | direct |
| point–box | clamp |
| box–box | per coordinate: the gap between the two intervals (0 if they overlap), with witnesses at the interval ends or anywhere in the overlap |
| point–ball, ball–ball | along the line of centers |
| ball–box, ball–simplex, ball–ellipsoid | closest point of the other object to the ball's center, then step in by r |
| point–simplex | `closest_point_in_simplex` (existing) |
| point–ellipsoid | one secular equation in the ellipsoid's eigenbasis, solved by safeguarded Newton (the minimization counterpart of the existing trust-region solver) |
| point–halfspace, object–halfspace | one support evaluation |

**Everything else: GJK on support functions.** Simplex–simplex, simplex–box, simplex–ellipsoid, box–ellipsoid, box–simplex and ellipsoid–ellipsoid use the Gilbert–Johnson–Keerthi algorithm on the Minkowski difference A − B. It needs only the support functions of A and B, which exist for every type (`support_point`, added for the node fits).

- **State:** a simplex of at most d + 1 points of A − B, each stored as its pair (aᵢ, bᵢ), and barycentric weights from the distance subalgorithm. (Implemented with Wolfe's minor cycles: the affine minimizer of the simplex, by a rank-revealing least-squares solve, then a step back into the hull dropping points whose weight would go negative; robust to near-degenerate simplices. The signed-volume subalgorithm of Montanari et al. 2017 is an alternative.) The current witnesses are x = Σ λᵢ aᵢ and y = Σ λᵢ bᵢ, so a pair is always available.
- **Upper bound:** ‖x − y‖.
- **Certified lower bound:** for any unit vector u, d(A, B) ≥ min over x ∈ A of u·x − max over y ∈ B of u·y = −h_A(−u) − h_B(u), where h is the support function. GJK evaluates it at u = (y − x)/‖y − x‖ at every step at no extra cost.
- **Stopping:** when upper − lower ≤ tolerance · s, where s is the problem scale (the larger of the two objects' extents and center magnitudes, as for padding), or on hitting `max_iterations`. On a pair of polytopes GJK terminates in finitely many steps at the exact faces; with a curved object it converges linearly in practice.

**Consistency with `intersects`.** The pairwise routine first runs the existing exact `intersects` kernel. If it reports that the objects meet, the distance is exactly 0, the lower bound is 0, and GJK only supplies a common point. Otherwise the routine reports the GJK upper bound, which is positive. So "distance is 0" and "intersects" agree exactly, tangencies included.

### Accuracy pass (Newton polish)

Near the optimum, the distance is flat in the directions along the contact. A distance accurate to ε can leave witness points accurate only to about √(ε·R), with R a curvature radius, whenever a curved object is involved. Polytope pairs are already exact once GJK has identified the faces.

When an ellipsoid or ball is involved, the routine therefore finishes with a Newton pass on the reduced problem:

- **Unknowns:** the barycentric coordinates on the active face of each polytope side (from the GJK simplex), and u on the unit sphere for each ellipsoid side, with y = μ + L u.
- **Equations:** the KKT conditions of min ‖x − y‖² on those faces and spheres. That is a dense system of size at most 2d + 2, started from the GJK point and converging quadratically.
- **Acceptance:** the polished pair is kept only if it is feasible (barycentric coordinates nonnegative within rounding; points on the ellipsoid by construction) and its distance is no larger than the GJK one. Otherwise the GJK pair is returned. The lower bound is re-evaluated at the polished direction.

In tree queries the pass runs once, on the winning object only, never on the objects examined during the search. Its cost is negligible next to the search, so it is on by default. `DistanceOptions::polish = false` turns it off for users who want only the GJK accuracy.

### Farthest distance

Distance is convex, so its maximum over a polytope is attained at a vertex. Every supported farthest pair reduces to vertex enumeration plus a farthest-point problem from a point:

| Pair | Method |
| --- | --- |
| point–point, point–box, point–ball, point–simplex | closed form (farthest corner per coordinate, center plus radius, farthest vertex) |
| point–ellipsoid | the trust-region problem, solved by the existing 1D dual with primal recovery: certified upper bound and attained value |
| box–box | per coordinate: the farther of the two interval-end differences |
| box–ball | farthest box corner from the center, plus r |
| box–simplex | max over the simplex's vertices of the farthest box corner |
| ball–X | farthest point of X from the ball's center, plus r |
| simplex–X (X ≠ halfspace) | max over the simplex's vertices of the farthest point of X |
| segment | as a simplex with two vertices |

The reported distance is the attained value of the returned pair, which is a certified lower bound. The certified upper bound is returned alongside it. Only point–ellipsoid (and the pairs that reduce to it) has a gap between them, closed to tolerance by the 1D search and then by Newton on the secular equation when `polish` is on.

## Tree queries

The search uses the existing topology, node volumes and node boxes; no new per-node data is stored.

### Node bounds

- **Closest:** a certified lower bound on the distance from the query to everything under a node is the larger of two bounds: one against the node's box and one against its volume. Each uses the support-function bound above along the direction from the query's center to the node's center, plus closed forms where they are cheap (point–box, point–ball and box–box are exact). Node volumes are already padded, so rounding cannot make the bound unsound.
- **Farthest:** a certified upper bound is the smaller of the node box bound and the node volume bound, from the farthest-point oracles added for the node fits (`farthest_squared` and the cheap bounds), applied at the query's vertices or center plus radius.

### Search

- **Closest object:** best-first. A priority queue of nodes is ordered by lower bound. Pop the smallest. Stop when its bound exceeds the best reported distance found so far (strictly). At a leaf, run the pairwise routine.
- **Farthest object:** the mirror image, ordered by upper bound.
- **Ties** between objects are broken by the smaller index. The pruning test is strict, so a leaf that could tie is always evaluated.
- **Agreement with brute force:** a pruned leaf's reported distance is at least its node's lower bound, which exceeds the best so far, so it cannot win or tie. Leaves are ranked by the pairwise routine with the polish off, and only the winners are then polished. The tree therefore returns exactly what a brute-force loop returns that ranks every leaf the same way and polishes the winners: same indices, distances and points.
- **k nearest:** the same search with a bounded heap of the k best; prune against the k-th. Results sorted by distance, then index.
- **Batches:** independent queries run in parallel, as `collisions_batch` does.

### Tree against tree

`closest_pair(A, B)` and `farthest_pair(A, B)` are the distance counterparts of `collision_pairs`. They run a best-first search over node pairs, with node–node bounds built from the same ingredients (box–box exact, support-function bounds between node volumes) and the existing rule of splitting the node with the larger measure. Leaf pairs use the pairwise routine. Self variants (`self_closest_pair`, excluding an object paired with itself) follow the same expansion as `self_collision_pairs`. `farthest_pair` is available when the two leaf types form a supported farthest pair.

## API

### C++

```cpp
// Options for every distance routine; they never change the return type.
struct DistanceOptions
{
    double tolerance      = 1e-12; // stop GJK when upper - lower <= tolerance * problem scale
    int    max_iterations = 200;   // GJK iteration cap; the bracket is returned either way
    bool   polish         = true;  // Newton pass on the final witness pair
    int    num_threads    = 0;     // batch queries only; 0 = all
};

// Two objects
struct DistanceResult
{
    double          distance;  // the reported distance: ||a_point - b_point||
    double          bound;     // certified: lower bound (closest) or upper bound (farthest)
    Eigen::VectorXd a_point;   // in the first object
    Eigen::VectorXd b_point;   // in the second object
};

DistanceResult closest_points( const A& a, const B& b, const DistanceOptions& = {} );
DistanceResult farthest_points( const A& a, const B& b, const DistanceOptions& = {} );
double closest_distance( const A& a, const B& b, const DistanceOptions& = {} );
double farthest_distance( const A& a, const B& b, const DistanceOptions& = {} );

// A query against a tree
struct ObjectDistance
{
    int             index;        // the object in the tree; -1 if the tree is empty
    double          distance;     // +inf (closest) or -inf (farthest) if the tree is empty
    double          bound;
    Eigen::VectorXd query_point;  // in the query
    Eigen::VectorXd object_point; // in object(index)
};

ObjectDistance tree.closest( q, opts );
ObjectDistance tree.farthest( q, opts );
std::vector<ObjectDistance> tree.closest_k( q, k, opts );   // sorted by distance, then index
std::vector<ObjectDistance> tree.farthest_k( q, k, opts );
std::vector<ObjectDistance> tree.closest_batch( queries, opts );
std::vector<ObjectDistance> tree.farthest_batch( queries, opts );

// Two trees
struct PairDistance
{
    int             index_a, index_b;
    double          distance;
    double          bound;
    Eigen::VectorXd point_a, point_b;
};

PairDistance closest_pair( const TreeA& A, const TreeB& B, opts );
PairDistance farthest_pair( const TreeA& A, const TreeB& B, opts );
PairDistance self_closest_pair( const Tree& T, opts );
```

As with `collisions`, every tree query also accepts a raw `Eigen::VectorXd` as a point.

The convenience functions are named `closest_distance` and `farthest_distance` rather than `distance`, which would be ambiguous with `std::distance` for code that has `using namespace std`.

### Python

- The same names. Options are keyword arguments (`tolerance`, `max_iterations`, `polish`, `num_threads`).
- Single queries return small result objects with the same attributes as the C++ structs.
- Batch queries return one object whose attributes are arrays: `index` (n,), `distance` (n,), `bound` (n,), `query_point` (n, d), `object_point` (n, d). A user who wants only indices reads `.index`.
- Point batches take an (n, d) array, as `point_collisions_batch` does: `point_closest_batch`, `point_farthest_batch`.
- Unsupported farthest pairs raise `TypeError` naming the pair.

## Testing

- **Pairwise correctness against a reference.** Closest distance between two convex sets is a second-order cone program. `dev/reference_distances.py` solves it with cvxpy and Clarabel for fixed configurations of every pair, including tangent, overlapping, nearly parallel and very thin cases. The C++ tests check that the reference distance lies within the returned bracket, and that the witness points lie in their objects and realize the distance.
- **Certificates.** On random pairs: the lower bound is at most the distance, which is at most the upper bound. For farthest pairs, also against dense boundary sampling and full corner enumeration.
- **Polish.** Witness points agree with the reference to near machine precision on well-conditioned curved pairs; polish never increases the distance; `polish = false` still satisfies the bracket.
- **Consistency.** `closest_distance == 0` exactly when `intersects` is true, on the existing tangency fixtures (powers of two, so tangencies are exact).
- **Non-unique witnesses.** Parallel faces: the distance and the separation vector match the reference; the points lie in their objects.
- **Trees.** For every tree family, leaf type and query type: `closest`, `farthest` and `closest_k` agree with brute force over the pairwise routine exactly (index, distance and points), under every build-option variant. `closest_pair` and `farthest_pair` agree with brute force over all leaf pairs.
- **Compile-time exclusions.** The excluded farthest pairs fail a `static_assert` with a message naming them; the test checks the trait behind it (`detail::is_farthest_pair`), and a Python test checks that they raise `TypeError`.
- **Sanitizers:** ASan+UBSan and TSan on the new tests, as for the intersection work.

## Implementation phases

1. **Pairwise closest:** closed forms, point–ellipsoid projection, GJK with Wolfe's minor cycles and certified lower bound, consistency with `intersects`, reference fixtures and tests.
2. **Accuracy pass:** KKT Newton polish for curved pairs, acceptance test, `polish` option.
3. **Pairwise farthest:** vertex reductions and point–ellipsoid trust region; compile-time exclusions.
4. **Tree queries:** node bounds, best-first search, `closest`/`farthest`, `_k`, `_batch`; brute-force agreement tests.
5. **Tree against tree:** `closest_pair`, `farthest_pair`, `self_closest_pair`.
6. **Python, docs, examples:** bindings and tests, a 2D example drawing closest and farthest witness pairs against a tree, README and CHANGELOG.

Each phase is one or a few commits with the same verification as before (Release, sanitizers, Python wheel, docs check).

## Open questions

1. **Default tolerance.** 1e-12 relative to the problem scale is proposed. Lower costs a few GJK iterations on curved pairs; higher makes the reported distance visibly approximate before polish.
2. **Release.** Ship with 0.4.0 (the branch is not yet merged), or as 0.5.0 on a new branch from `bvh-families`.
3. **k-nearest naming.** `closest_k` / `farthest_k` is proposed; `k_closest` reads slightly better in English but sorts away from `closest` in documentation indexes.

## Deferred

- Farthest box–ellipsoid (exact by corner enumeration up to a dimension cap) and ellipsoid–ellipsoid (exact to tolerance in 2D by a certified search over directions; certified bounds in any dimension).
- Hausdorff distance between two objects or two trees.
- "All objects within distance r" (a closest-distance range query; for point queries this is already `collisions(Ball{p, r})`).
- Signed distance and penetration depth.
- Distance in a leaf's own metric: the smallest τ at which the scaled leaf meets the query.
