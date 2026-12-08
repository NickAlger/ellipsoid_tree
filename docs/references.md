# References

The literature behind ellipsoid_tree, by topic, with notes on how the
library's methods relate to (and where they differ from) the cited work.
The README lists the key references; this page is the full account.

Contents:
[origin](#origin) ·
[bounding volume hierarchies](#bounding-volume-hierarchies) ·
[ball and sphere trees](#ball-trees-and-sphere-trees) ·
[ellipsoid trees](#ellipsoid-trees-and-ellipsoidal-bounding-volumes) ·
[minimum-volume ellipsoids](#minimum-volume-enclosing-ellipsoids) ·
[smallest enclosing balls](#smallest-enclosing-balls) ·
[Frank–Wolfe](#frank-wolfe-methods-the-common-thread) ·
[pairwise intersection tests](#exact-pairwise-intersection-tests) ·
[distances](#closest-and-farthest-distances) ·
[nearest-object search](#nearest-object-search-and-k-d-trees) ·
[dual-tree descent](#dual-tree-descent-tree-against-tree) ·
[batch picking](#batch-picking-and-orderings) ·
[software](#software)

## Origin

- N. Alger, T. Hartland, N. Petra, and O. Ghattas. *Point spread function
  approximation of high-rank Hessians with locally supported nonnegative
  integral kernels.* SIAM Journal on Scientific Computing 46(3), A1658–A1689,
  2024.

  The library grew out of the point-spread-function probing in this paper:
  impulse responses whose supports are (approximately) ellipsoids, many
  thousands of them, which must be tested for overlap and grouped into
  batches of mutually non-overlapping members (see
  [batch picking](#batch-picking-and-orderings)).

## Bounding volume hierarchies

- S. M. Rubin and T. Whitted. *A 3-dimensional representation for fast
  rendering of complex scenes.* SIGGRAPH 1980, Computer Graphics 14(3),
  110–116. [doi:10.1145/965105.807479](https://doi.org/10.1145/965105.807479)
- T. L. Kay and J. T. Kajiya. *Ray tracing complex scenes.* SIGGRAPH 1986,
  Computer Graphics 20(4), 269–278.
- S. Gottschalk, M. C. Lin, and D. Manocha. *OBBTree: a hierarchical structure
  for rapid interference detection.* SIGGRAPH 1996, 171–180.
- G. van den Bergen. *Efficient collision detection of complex deformable
  models using AABB trees.* Journal of Graphics Tools 2(4), 1–13, 1997.
- J. T. Klosowski, M. Held, J. S. B. Mitchell, H. Sowizral, and K. Zikan.
  *Efficient collision detection using bounding volume hierarchies of k-DOPs.*
  IEEE Transactions on Visualization and Computer Graphics 4(1), 21–36, 1998.
- C. Ericson. *Real-Time Collision Detection.* Morgan Kaufmann, 2004.
- Wikipedia: [Bounding volume hierarchy](https://en.wikipedia.org/wiki/Bounding_volume_hierarchy).

Rubin–Whitted introduced hierarchies of bounding volumes for rendering; Kay
and Kajiya's slabs (intersections of pairs of parallel planes) are the
origin of the slab test used here for segment–box intersection.
Gottschalk–Lin–Manocha (oriented boxes), van den Bergen (AABB trees for
deformable models) and Klosowski et al. (k-DOPs) are the standard references
for the choice of node volume and for tree-against-tree traversal; Ericson's
book is the standard practitioner's account of all of it.

**How ellipsoid_tree fits in.** The three tree classes share one heap-layout
topology (a balanced binary tree over the leaves, each node's leaves sorted
along the axis where their centers spread most and split so that the tree
is as shallow as possible, as in a complete binary tree) and differ only in
the node volume: box, ball or ellipsoid. Two choices differ from typical collision-detection
libraries:

- *Soundness over speed at the margins.* Every node test may report "maybe"
  but never "disjoint" wrongly: node volumes are padded by a relative √ε,
  every node also keeps its box, which is tested first, and leaves are tested
  with the same exact kernels as the pairwise `intersects`. Tree queries
  therefore return exactly what a brute-force loop returns, tangencies
  included, rather than an approximation of it.
- *Nodes fitted to arbitrary leaves.* Ball and ellipsoid nodes are fitted
  around leaves that may themselves be points, boxes, balls, ellipsoids or
  simplices, with an exact containment certificate for each (see the next
  sections).

## Ball trees and sphere trees

- S. M. Omohundro. *Five balltree construction algorithms.* Technical Report
  TR-89-063, International Computer Science Institute, Berkeley, 1989.
- I. J. Palmer and R. L. Grimsdale. *Collision detection for animation using
  sphere-trees.* Computer Graphics Forum 14(2), 105–116, 1995.
- P. M. Hubbard. *Collision detection for interactive graphics applications.*
  IEEE Transactions on Visualization and Computer Graphics 1(3), 218–230, 1995.
- P. M. Hubbard. *Approximating polyhedra with spheres for time-critical
  collision detection.* ACM Transactions on Graphics 15(3), 179–210, 1996.
- Wikipedia: [Ball tree](https://en.wikipedia.org/wiki/Ball_tree).

Omohundro compares top-down, bottom-up and online constructions of ball trees
over points for geometric learning; Palmer–Grimsdale and Hubbard build sphere
trees approximating solid models for collision detection. `BallTree<Point>`
is the classical ball tree; `BallTree<Leaf>` extends it to leaves that are
boxes, balls, ellipsoids or simplices. The topology here is fixed by the
shared split, so the construction question these papers study is
replaced by a fitting question: given a node's leaves, find the smallest ball
containing them ([below](#smallest-enclosing-balls)).

## Ellipsoid trees and ellipsoidal bounding volumes

- S. Liu, C. C. L. Wang, K.-C. Hui, X. Jin, and H. Zhao. *Ellipsoid-tree
  construction for solid objects.* ACM Symposium on Solid and Physical
  Modeling (SPM 2007), 303–308.
  [doi:10.1145/1236246.1236289](https://doi.org/10.1145/1236246.1236289)
- S. Liu, C. C. L. Wang, K.-C. Hui, X. Jin, and H. Zhao. *Approximating solid
  objects by ellipsoid-tree.* CAD/Graphics 2009, 134–139.
- E. Rimon and S. P. Boyd. *Obstacle collision detection using best ellipsoid
  fit.* Journal of Intelligent and Robotic Systems 18(2), 105–126, 1997.
  [doi:10.1023/A:1007960531949](https://doi.org/10.1023/A:1007960531949)
- W. Wang, J. Wang, and M.-S. Kim. *An algebraic condition for the separation
  of two ellipsoids.* Computer Aided Geometric Design 18(6), 531–539, 2001.
- Y.-K. Choi, J.-W. Chang, W. Wang, M.-S. Kim, and G. Elber. *Continuous
  collision detection for ellipsoids.* IEEE Transactions on Visualization and
  Computer Graphics 15(2), 311–325, 2009.

Liu et al. introduced the name *ellipsoid-tree* for a bounding volume
hierarchy of ellipsoids, built top-down for a solid mesh model: each level
splits the volume into k parts, each covered by an ellipsoid, with the
ellipsoids chosen to keep small an error that combines the volume they
enclose outside the model with how well they follow its shape. They
show tighter bounds than sphere trees, which is the same motivation as here.
Rimon and Boyd approximate robot links and obstacles by minimum-volume
(Löwner–John) enclosing ellipsoids and estimate distances between them via an
eigenvalue problem; the ellipsoid nodes here are fitted toward the same
Löwner–John ellipsoids. Wang, Wang and Kim decide whether two static
ellipsoids are separated algebraically, from the roots of their
characteristic equation, an alternative to the Gilitschenski–Hanebeck
criterion used here ([below](#exact-pairwise-intersection-tests)); Choi et
al. extend that condition to continuous collision detection between moving
ellipsoids.

**Differences.** `EllipsoidTree` is a general-purpose index rather than an
approximation of one solid: its leaves are arbitrary objects (often
ellipsoids themselves), the topology comes from the shared split, and
each node ellipsoid is fitted to the node's leaves (by default from all of
them, or from the two children for O(n) builds) and then scaled by an exact
farthest-point computation so that containment is certified, not sampled.

## Minimum-volume enclosing ellipsoids

The minimum-volume ellipsoid containing a set is its *Löwner–John ellipsoid*.

- F. John. *Extremum problems with inequalities as subsidiary conditions.* In
  *Studies and Essays Presented to R. Courant on his 60th Birthday*,
  Interscience, New York, 1948, 187–204.
- S. Boyd and L. Vandenberghe. *Convex Optimization.* Cambridge University
  Press, 2004, §8.4.1 (minimum-volume ellipsoid around a set).
  [Free PDF](https://web.stanford.edu/~boyd/cvxbook/).
- L. G. Khachiyan. *Rounding of polytopes in the real number model of
  computation.* Mathematics of Operations Research 21(2), 307–320, 1996.
  [doi:10.1287/moor.21.2.307](https://doi.org/10.1287/moor.21.2.307)
- P. Kumar and E. A. Yıldırım. *Minimum-volume enclosing ellipsoids and core
  sets.* Journal of Optimization Theory and Applications 126(1), 1–21, 2005.
- E. A. Yıldırım. *On the minimum volume covering ellipsoid of ellipsoids.*
  SIAM Journal on Optimization 17(3), 621–641, 2006.
- M. J. Todd and E. A. Yıldırım. *On Khachiyan's algorithm for the computation
  of minimum-volume enclosing ellipsoids.* Discrete Applied Mathematics
  155(13), 1731–1744, 2007.
  [doi:10.1016/j.dam.2007.02.013](https://doi.org/10.1016/j.dam.2007.02.013)
- S. D. Ahipaşaoğlu, P. Sun, and M. J. Todd. *Linear convergence of a modified
  Frank–Wolfe algorithm for computing minimum-volume enclosing ellipsoids.*
  Optimization Methods and Software 23(1), 5–19, 2008.
- M. J. Todd. *Minimum-Volume Ellipsoids: Theory and Algorithms.* SIAM, 2016.
- Wikipedia: [John ellipsoid](https://en.wikipedia.org/wiki/John_ellipsoid).

John's 1948 paper shows that the minimum-volume ellipsoid circumscribed
about a convex body in R^d, shrunk about its center by a factor of d, lies
inside the body (the companion statement for the maximum-volume inscribed
ellipsoid came later). Boyd and Vandenberghe write the problem as a convex program (a
log-determinant maximization with one linear matrix inequality per ellipsoid
by the S-procedure); `dev/reference_fits.py` solves exactly that program to
produce the test references. Khachiyan's algorithm solves the dual, a
D-optimal design problem over probability measures on the points, by
moving weight to the point farthest in the current metric; Kumar–Yıldırım
add an initialization from 2d extreme points that improves the complexity
bound and yields a small core set, Todd–Yıldırım add "away" steps that remove weight from unhelpful points, and Ahipaşaoğlu–Sun–Todd
prove that the away-step version converges linearly. Todd's book is the
comprehensive reference.

**How ellipsoid_tree uses it** (`fit_ellipsoid` in `bvh.hpp`):

- *Sets, not points.* The leaves of a node are sets (boxes, balls,
  ellipsoids, simplices), so the "farthest point" in each step comes from an
  exact farthest-point oracle per leaf type, as in Yıldırım's 2006 extension
  to ellipsoids. The dual measure is a set of atoms at the oracle's points.
- *Initialization and away steps* follow Kumar–Yıldırım and Todd–Yıldırım,
  with the 2d extreme points taken along the moment-matched axes.
- *A budget, not a tolerance.* The refinement runs at most
  `shape_iterations` steps (default 20), which reaches within a few percent
  of the optimal volume; the iterate of smallest scaled volume, the
  moment-matched starting shape included, is kept, so refinement never makes
  a node larger.
- *Certified containment.* The chosen shape is scaled by the exact maximum of
  the metric over the leaves, so every leaf is contained regardless of how
  far the iteration got. A small regularization (`shape_regularization`)
  keeps nodes around flat clusters of leaves full-dimensional.
- The cheap alternative (`shape_iterations = 0`) is moment matching: the
  covariance of the uniform distribution on the leaves, scaled to contain
  them, a standard heuristic with no optimality guarantee.

## Smallest enclosing balls

- M. Bădoiu and K. L. Clarkson. *Smaller core-sets for balls.* SODA 2003,
  801–802.
- M. Bădoiu and K. L. Clarkson. *Optimal core-sets for balls.* Computational
  Geometry 40(1), 14–22, 2008.
  [doi:10.1016/j.comgeo.2007.04.002](https://doi.org/10.1016/j.comgeo.2007.04.002)
- P. Kumar, J. S. B. Mitchell, and E. A. Yıldırım. *Approximate minimum
  enclosing balls in high dimensions using core-sets.* ACM Journal of
  Experimental Algorithmics 8, 2003.
- E. A. Yıldırım. *Two algorithms for the minimum enclosing ball problem.*
  SIAM Journal on Optimization 19(3), 1368–1391, 2008.
  [doi:10.1137/070690419](https://doi.org/10.1137/070690419)
- Wikipedia: [Bounding sphere](https://en.wikipedia.org/wiki/Bounding_sphere).

Bădoiu and Clarkson give the simple iteration that repeatedly steps the
center toward the farthest point, with core-set bounds independent of the
dimension; Kumar–Mitchell–Yıldırım treat sets of balls as well as points;
Yıldırım relates the iteration to Frank–Wolfe on the dual problem, with an
exact line search, and adds away steps that drop points from the working
core set.

**How ellipsoid_tree uses it** (`fit_ball` in `bvh.hpp`): Yıldırım's
algorithm with away steps, the farthest point coming from the exact
Euclidean farthest-point oracle of each leaf type (so ball and ellipsoid
leaves count as whole sets), within the same `shape_iterations` budget. The
best center seen is kept only if its certified radius beats the box-centered
ball, which is the cheap fit. Merging two child balls (`FitMode::from_children`)
uses the closed form for the smallest ball around two balls, which is exact.

## Frank-Wolfe methods (the common thread)

- M. Frank and P. Wolfe. *An algorithm for quadratic programming.* Naval
  Research Logistics Quarterly 3(1–2), 95–110, 1956.
- P. Wolfe. *Finding the nearest point in a polytope.* Mathematical
  Programming 11, 128–149, 1976.
  [doi:10.1007/BF01580381](https://doi.org/10.1007/BF01580381)
- M. Jaggi. *Revisiting Frank–Wolfe: projection-free sparse convex
  optimization.* ICML 2013, PMLR 28(1), 427–435.
- S. Lacoste-Julien and M. Jaggi. *On the global linear convergence of
  Frank–Wolfe optimization variants.* NIPS 28, 2015, 496–504.
- L. Montaut, Q. Le Lidec, V. Petrík, J. Sivic, and J. Carpentier. *Collision
  detection accelerated: an optimization perspective.* Robotics: Science and
  Systems XVIII, 2022.
- Wikipedia: [Frank–Wolfe algorithm](https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm).

Three algorithms in this library are Frank–Wolfe methods over convex hulls,
each driven by a "linear minimization oracle" that only needs one extreme
point per step: Khachiyan's ellipsoid fit, the Bădoiu–Clarkson ball fit, and
GJK (Montaut et al. make the identification explicit). A fourth use is a
certificate rather than a solver: the box–ellipsoid intersection test runs
coordinate descent and takes its certified lower bound from the Frank–Wolfe
duality gap. Lacoste-Julien and Jaggi analyze the away-step and
Wolfe-minimum-norm-point variants used here; Jaggi gives the duality-gap
certificate.

## Exact pairwise intersection tests

- I. Gilitschenski and U. D. Hanebeck. *A direct method for checking overlap
  of two hyperellipsoids.* Sensor Data Fusion: Trends, Solutions, Applications
  (SDF), 2014, 1–6. [doi:10.1109/SDF.2014.6954724](https://doi.org/10.1109/SDF.2014.6954724)
- J. W. Perram and M. S. Wertheim. *Statistical mechanics of hard ellipsoids.
  I. Overlap algorithm and the contact function.* Journal of Computational
  Physics 58(3), 409–416, 1985.
- R. P. Brent. *Algorithms for Minimization without Derivatives.*
  Prentice-Hall, 1973.
- I. Pólik and T. Terlaky. *A survey of the S-lemma.* SIAM Review 49(3),
  371–418, 2007. [doi:10.1137/S003614450444614X](https://doi.org/10.1137/S003614450444614X)
- R. G. Bland. *New finite pivoting rules for the simplex method.* Mathematics
  of Operations Research 2(2), 103–107, 1977.
- T. L. Kay and J. T. Kajiya (above) for the slab test.

The ellipsoid–ellipsoid test uses Gilitschenski and Hanebeck's overlap
criterion: in the generalized eigenbasis of the two shape matrices, the
ellipsoids overlap exactly when a one-dimensional function K(s), convex on
(0, 1), stays nonnegative. (They credit the representation of K to Ros,
Sabater and Thomas, 2002, and its convexity to Perram and Wertheim, 1985.)
**Difference:** Gilitschenski and Hanebeck decide the sign of min K without
numerical optimization, by counting polynomial roots with Sturm sequences;
here it is decided numerically, by an eigendecomposition and a scalar
minimization (Brent's method) that stops as soon as K goes negative, after
cheap bounding-box and separating-hyperplane screens. Several other cells
reduce, by the S-lemma (one quadratic constraint, so no duality gap), to
one-dimensional duals: ball–ellipsoid and the ball and ellipsoid node fits'
containment checks. Polytope–polytope cells (box–simplex, simplex–simplex)
are linear feasibility problems, solved by a small dense phase-I simplex
method with Bland's anti-cycling rule. Box–ellipsoid is a box-constrained
convex quadratic program in the ellipsoid's metric, solved by coordinate
descent with a Frank–Wolfe duality-gap lower bound (Jaggi, above), and, in
dimension up to 4, by exact face enumeration when the two bounds cannot
decide. The README's
[intersection table](../README.md#the-intersection-table) lists every cell.

## Closest and farthest distances

- E. G. Gilbert, D. W. Johnson, and S. S. Keerthi. *A fast procedure for
  computing the distance between complex objects in three-dimensional space.*
  IEEE Journal on Robotics and Automation 4(2), 193–203, 1988.
  [doi:10.1109/56.2083](https://doi.org/10.1109/56.2083)
- P. Wolfe (above), *Finding the nearest point in a polytope.*
- M. Montanari, N. Petrinic, and E. Barbieri. *Improving the GJK algorithm for
  faster and more reliable distance queries between convex objects.* ACM
  Transactions on Graphics 36(3), article 30, 2017.
  [doi:10.1145/3083724](https://doi.org/10.1145/3083724)
- J. J. Moré and D. C. Sorensen. *Computing a trust region step.* SIAM Journal
  on Scientific and Statistical Computing 4(3), 553–572, 1983.
  [doi:10.1137/0904038](https://doi.org/10.1137/0904038)
- D. Eberly. *Distance from a point to an ellipse, an ellipsoid, or a
  hyperellipsoid.* Geometric Tools.
  [PDF](https://www.geometrictools.com/Documentation/DistancePointEllipseEllipsoid.pdf)
- R. M. Karp. *Reducibility among combinatorial problems.* In *Complexity of
  Computer Computations*, Plenum Press, 1972, 85–103.
- Wikipedia: [Gilbert–Johnson–Keerthi distance algorithm](https://en.wikipedia.org/wiki/Gilbert%E2%80%93Johnson%E2%80%93Keerthi_distance_algorithm),
  [Support function](https://en.wikipedia.org/wiki/Support_function),
  [Minkowski addition](https://en.wikipedia.org/wiki/Minkowski_addition).

GJK computes the distance between two convex sets as the minimum norm of
their Minkowski difference, using only the support functions of the two
sets. **Differences.** The simplex GJK carries is maintained here with
Wolfe's minor cycles (affine minimizer, then a step back into the hull) in
place of Johnson's subalgorithm or Montanari et al.'s signed volumes; every
step also yields a certified lower bound from the current separating
direction, so the reported distance comes with a bracket. When an
ellipsoid is involved, a final Newton pass on the optimality conditions of
the reduced problem (active polytope face and ellipsoid boundary, the latter
parametrized as c + L u with ‖u‖ = 1) brings the witness points to full
precision; this pass is specific to this library. Closest distances are
reported as exactly 0 whenever the exact intersection test says the objects
meet.

Point–ellipsoid projection and the point–ellipsoid farthest point are
trust-region subproblems: their solutions satisfy a secular equation in the
ellipsoid's eigenbasis (Moré–Sorensen, including the "hard case"; Eberly for
the projection), solved here by a one-dimensional dual search with a
certified bound, then safeguarded Newton. Farthest distances between other
pairs reduce to these by convexity (the maximum over a polytope is at a
vertex). Two pairs are not offered. Between a box and an ellipsoid,
choosing the box corner contains the maximization of a convex quadratic form
over the cube, which is NP-hard (it contains MAX-CUT, one of Karp's
problems). Between two ellipsoids, the problem is a nonconvex maximization
with two ball constraints, for which no robust exact method is known.

## Nearest-object search and k-d trees

- J. L. Bentley. *Multidimensional binary search trees used for associative
  searching.* Communications of the ACM 18(9), 509–517, 1975.
- J. H. Friedman, J. L. Bentley, and R. A. Finkel. *An algorithm for finding
  best matches in logarithmic expected time.* ACM Transactions on
  Mathematical Software 3(3), 209–226, 1977.
- G. R. Hjaltason and H. Samet. *Distance browsing in spatial databases.* ACM
  Transactions on Database Systems 24(2), 265–318, 1999.
  [doi:10.1145/320248.320255](https://doi.org/10.1145/320248.320255)
- G. R. Hjaltason and H. Samet. *Incremental distance join algorithms for
  spatial databases.* SIGMOD 1998, 237–248.

`KDTree` is a median-split k-d tree (Bentley) with the branch-and-bound
k-nearest-neighbor search of Friedman, Bentley and Finkel. The tree distance
queries (`closest`, `closest_k`, `farthest`, ...) are the best-first,
priority-queue search of Hjaltason and Samet, and the tree-against-tree
`closest_pair` / `farthest_pair` are its distance-join counterpart.
**Differences.** Node bounds are certified (box distances and
support-function bounds on padded node volumes), pruning is strict so that
ties are always evaluated, and objects are ranked by the same pairwise
routine a brute-force loop would use; the result is identical to brute
force, ties included (broken by index).

## Dual-tree descent (tree against tree)

`collision_pairs(A, B)` and `self_collision_pairs()` descend two trees (or
one tree against itself) simultaneously: a pair of nodes is discarded when
their volumes are disjoint, and otherwise the node with the larger size
measure is split (the mean width for boxes and balls, and an upper bound on
it for ellipsoids, so that sizes compare across node families). The self variant expands a node paired with
itself into (left, left), (right, right) and (left, right), so each
unordered pair of leaves is visited once. This simultaneous descent appears
independently in N-body simulation, hierarchical matrices, collision
detection, spatial databases and machine learning.

**N-body and tree codes (cluster–cluster interaction)**

- A. W. Appel. *An efficient program for many-body simulation.* SIAM Journal
  on Scientific and Statistical Computing 6(1), 85–103, 1985.
  [doi:10.1137/0906008](https://doi.org/10.1137/0906008)
- J. Barnes and P. Hut. *A hierarchical O(N log N) force-calculation
  algorithm.* Nature 324, 446–449, 1986. (particle–cell only)
- L. Greengard and V. Rokhlin. *A fast algorithm for particle simulations.*
  Journal of Computational Physics 73, 325–348, 1987.
- L. Greengard. *The Rapid Evaluation of Potential Fields in Particle Systems.*
  MIT Press, 1988.
- P. B. Callahan and S. R. Kosaraju. *A decomposition of multidimensional
  point sets with applications to k-nearest-neighbors and n-body potential
  fields.* Journal of the ACM 42(1), 67–90, 1995 (conference version: STOC
  1992, 546–556).
- W. Dehnen. *A hierarchical O(N) force calculation algorithm.* Journal of
  Computational Physics 179(1), 27–42, 2002.

Appel's program is the earliest of these: it interacts *clusters with
clusters* by descending a tree against itself, splitting the larger of two
nodes until they are well separated, which is exactly the shape of the
descent here (with "disjoint volumes" in place of "well separated").
Barnes–Hut interacts particles with cells only; the fast multipole method
and Dehnen's method return to cell–cell interactions.

**Panel clustering and hierarchical matrices (block cluster trees)**

- W. Hackbusch and Z. P. Nowak. *On the fast matrix multiplication in the
  boundary element method by panel clustering.* Numerische Mathematik 54,
  463–491, 1989.
- W. Hackbusch. *A sparse matrix arithmetic based on H-matrices. Part I:
  Introduction to H-matrices.* Computing 62, 89–108, 1999.
- L. Grasedyck and W. Hackbusch. *Construction and arithmetics of
  H-matrices.* Computing 70, 295–334, 2003.
- S. Börm, L. Grasedyck, and W. Hackbusch. *Introduction to hierarchical
  matrices with applications.* Engineering Analysis with Boundary Elements
  27(5), 405–422, 2003.
- W. Hackbusch. *Hierarchical Matrices: Algorithms and Analysis.* Springer,
  2015. Chapter 5, 83–116 (block cluster trees: Sections 5.5–5.7, 107–116).

The block cluster tree of a hierarchical matrix is the same descent of a
cluster tree against itself, stopped at an admissibility condition.

**Collision detection and spatial joins (bounding volume hierarchy pairs)**

- P. M. Hubbard (1995, 1996), I. J. Palmer and R. L. Grimsdale (1995), S.
  Gottschalk, M. C. Lin, and D. Manocha (1996), G. van den Bergen (1997):
  see [above](#bounding-volume-hierarchies).
- T. Brinkhoff, H.-P. Kriegel, and B. Seeger. *Efficient processing of spatial
  joins using R-trees.* SIGMOD 1993, 237–246.

**Dual-tree methods in machine learning**

- K. Deng and A. W. Moore. *Multiresolution instance-based learning.* IJCAI
  1995, 1233–1241. (the mrkd-tree, a single-tree precursor of the dual-tree
  methods)
- A. G. Gray and A. W. Moore. *'N-body' problems in statistical learning.*
  NIPS 13, 2000, 521–527.
- P. Ram, D. Lee, W. B. March, and A. G. Gray. *Linear-time algorithms for
  pairwise statistical problems.* NIPS 22, 2009.
- R. R. Curtin, W. B. March, P. Ram, D. V. Anderson, A. G. Gray, and C. L.
  Isbell. *Tree-independent dual-tree algorithms.* ICML 2013, PMLR 28(3),
  1435–1443.
- R. R. Curtin, D. Lee, W. B. March, and P. Ram. *Plug-and-play dual-tree
  algorithm runtime analysis.* Journal of Machine Learning Research 16(101),
  3269–3297, 2015.

Gray and Moore frame all-point-pairs computations in statistics as
"N-body" problems and give dual kd-tree algorithms for them (Gray later
calls the class "generalized N-body problems"); Curtin et al. separate the tree, the traversal and
the problem-specific pruning rule, which is how the descent is organized
here too: one traversal (`visit_pairs`), with the node test supplied by the
node families.

## Batch picking and orderings

- T. F. Gonzalez. *Clustering to minimize the maximum intercluster distance.*
  Theoretical Computer Science 38, 293–306, 1985.
- Wikipedia: [Greedy coloring](https://en.wikipedia.org/wiki/Greedy_coloring),
  [Farthest-first traversal](https://en.wikipedia.org/wiki/Farthest-first_traversal).

`pick_batches` partitions objects into batches of mutually non-overlapping
members, the problem of the point-spread-function paper
([origin](#origin)). It computes the overlap graph once (dual-tree
self-collision) and takes greedy independent sets of it, which is greedy
coloring of the overlap graph. Candidates are considered in a batch-wise
variant of farthest-first order of their anchor points (Gonzalez's
traversal, with distances to the picked anchors updated after each batch), so
each batch spreads evenly through the domain. `geometric_sort` orders points by the recursive
median splits of a k-d tree (Bentley, above).

## Software

- [Eigen](https://eigen.tuxfamily.org) for linear algebra.
- [stb_image_write](https://github.com/nothings/stb) (public domain) for PNG
  encoding; [doctest](https://github.com/doctest/doctest) for testing;
  [doxygen-awesome-css](https://github.com/jothepro/doxygen-awesome-css) for the
  API-reference theme.
- S. Diamond and S. Boyd. *CVXPY: a Python-embedded modeling language for
  convex optimization.* Journal of Machine Learning Research 17(83), 1–5, 2016;
  and P. J. Goulart and Y. Chen. *Clarabel: an interior-point solver for conic
  programs with quadratic objectives.* Mathematical Programming Computation,
  2026 ([doi:10.1007/s12532-026-00320-7](https://doi.org/10.1007/s12532-026-00320-7);
  [arXiv:2405.12762](https://arxiv.org/abs/2405.12762)). Used by
  `dev/reference_fits.py` and `dev/reference_distances.py` to compute the
  exact optima the tests check against (not a dependency of the library).
