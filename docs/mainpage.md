# ellipsoid_tree API reference {#mainpage}

**Exact intersection tests, distances, and bounding volume hierarchies for
ellipsoids and friends** — points, boxes, balls, ellipsoids, and simplices in
R^d; intersections and closest/farthest distances for single pairs,
tree-accelerated queries, and tree-vs-tree sweeps, with box, ball or
ellipsoid tree nodes. Header-only C++17, with Eigen as the only dependency.

This site is the **API reference** (generated from the headers). For the project
overview, installation, the intersection and distance tables, and worked examples with figures,
see the main documentation on GitHub:

- [Project README](https://github.com/NickAlger/ellipsoid_tree#readme) — overview, installation, the intersection and distance tables
- [Worked examples](https://github.com/NickAlger/ellipsoid_tree/tree/main/docs) — each page is a complete program, its actual output, and the figures it draws
- [Source repository](https://github.com/NickAlger/ellipsoid_tree)

## Where to start

Include the umbrella header `ellipsoid_tree/ellipsoid_tree.hpp` and reach for:

- **Objects** — `ellipsoid_tree::Point`, `ellipsoid_tree::AABB`, `ellipsoid_tree::Ball`, `ellipsoid_tree::Ellipsoid`, `ellipsoid_tree::Simplex`
- **Pairwise tests** — `ellipsoid_tree::intersects`
- **Distances** — `ellipsoid_tree::closest_points`, `ellipsoid_tree::farthest_points` (pairs), `closest` / `farthest` / `closest_k` on any tree, `ellipsoid_tree::closest_pair`, `ellipsoid_tree::farthest_pair`, `ellipsoid_tree::self_closest_pair`
- **Spatial trees** — `ellipsoid_tree::AABBTree`, `ellipsoid_tree::BallTree`, `ellipsoid_tree::EllipsoidTree` (over any leaf type), built with `ellipsoid_tree::BuildOptions`, sharing `ellipsoid_tree::ObjectTree` and `ellipsoid_tree::BVH`
- **Meshes & neighbors** — `ellipsoid_tree::SimplexMesh`, `ellipsoid_tree::KDTree`

Use **Classes** and **Files** in the sidebar to browse the full surface.
