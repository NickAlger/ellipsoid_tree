# SPDX-License-Identifier: MIT
"""Tests for the ellipsoid_tree Python bindings.

Array convention at the Python boundary: points are rows — point sets are
(n, d), simplex vertices (K, d), mesh cells (num_cells, d+1).
"""

import numpy as np
import pytest

import ellipsoid_tree as et


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def unit_square_mesh(m):
    xs = np.linspace(0.0, 1.0, m + 1)
    vertices = np.array([[x, y] for y in xs for x in xs])
    cells = []
    for jj in range(m):
        for ii in range(m):
            v00 = jj * (m + 1) + ii
            v10, v01 = v00 + 1, v00 + (m + 1)
            v11 = v01 + 1
            cells.append([v00, v10, v11])
            cells.append([v00, v11, v01])
    return vertices, np.array(cells, dtype=np.int32)


def test_pairwise_intersects_known_cases():
    a = et.Ball(np.zeros(2), 1.0)
    assert et.intersects(a, et.Ball(np.array([1.9, 0.0]), 1.0))
    assert not et.intersects(a, et.Ball(np.array([2.1, 0.0]), 1.0))

    # Thin diagonal ellipsoid vs corner box: bounding boxes overlap, exact test says no
    S = rot(np.pi / 4) @ np.diag([1.6**2, 0.12**2]) @ rot(np.pi / 4).T
    E = et.Ellipsoid(np.zeros(2), S)
    box = et.AABB(np.array([0.75, -1.2]), np.array([1.35, -0.6]))
    assert et.intersects(et.bounding_box(E), box)
    assert not et.intersects(box, E)

    tri = et.Simplex(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    assert et.intersects(et.Point(np.array([0.2, 0.2])), tri)
    assert not et.intersects(et.Point(np.array([0.8, 0.8])), tri)
    assert et.intersects(tri, et.Halfspace(np.array([1.0, 0.0]), 0.5))


def test_point_in_ellipsoid_matches_numpy():
    rng = np.random.default_rng(0)
    S = rot(0.7) @ np.diag([1.3, 0.2]) @ rot(0.7).T
    mu = np.array([0.3, -0.2])
    E = et.Ellipsoid(mu, S)
    Sinv = np.linalg.inv(S)
    for _ in range(200):
        p = rng.normal(size=2)
        expected = (p - mu) @ Sinv @ (p - mu) <= 1.0
        assert et.intersects(et.Point(p), E) == expected
        # tau scales the ellipsoid: E(tau) = scaled(E, tau)
        assert et.intersects(et.Point(p), E, tau=1.5) == et.intersects(et.Point(p), et.scaled(E, 1.5))


def random_objects(kind, n, d, rng):
    centers = rng.normal(scale=1.5, size=(n, d))
    if kind == "points":
        return centers
    if kind == "boxes":
        w = np.abs(rng.normal(scale=0.2, size=(n, d))) + 0.05
        return centers - w, centers + w
    if kind == "balls":
        return centers, rng.uniform(0.05, 0.5, size=n)
    if kind == "ellipsoids":
        Sigmas = np.empty((n, d, d))
        for ii in range(n):
            A = rng.normal(size=(d, d))
            Sigmas[ii] = 0.03 * (A @ A.T + 0.1 * np.eye(d))
        return centers, Sigmas
    vertices = rng.normal(scale=1.5, size=(3 * n, d))
    cells = np.arange(3 * n, dtype=np.int32).reshape(n, 3)
    vertices[cells[:, 1:]] = vertices[cells[:, :1]] + 0.4 * rng.normal(size=(n, 2, d))
    return vertices, cells


def build(family, kind, data, **options):
    make = {"points": family.from_points, "boxes": family.from_boxes, "balls": family.from_balls,
            "ellipsoids": family.from_ellipsoids, "mesh": family.from_mesh}[kind]
    return make(*data, **options) if isinstance(data, tuple) else make(data, **options)


KINDS = ["points", "boxes", "balls", "ellipsoids", "mesh"]
FAMILIES = [et.AABBTree, et.BallTree, et.EllipsoidTree]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_every_tree_class_matches_brute_force(family, kind):
    rng = np.random.default_rng(1)
    d = 2
    tree = build(family, kind, random_objects(kind, 40, d, rng))
    assert isinstance(tree, family)
    assert not isinstance(tree, et.AABBTree if family is not et.AABBTree else et.BallTree)
    assert len(tree) == 40 and tree.dim == d
    assert repr(tree).startswith(family.__name__ + "[")

    queries = [
        et.Point(rng.normal(size=d)),
        et.AABB(np.array([-0.5, -0.5]), np.array([0.4, 0.6])),
        et.Ball(rng.normal(size=d), 0.7),
        et.Ellipsoid(rng.normal(size=d), np.diag([0.5, 0.05])),
        et.Simplex(rng.normal(size=(3, d))),
        et.Segment(rng.normal(size=d), rng.normal(size=d)),
        et.Halfspace(np.array([1.0, 0.2]), -0.5),
    ]
    for q in queries:
        brute = [ii for ii in range(len(tree)) if et.intersects(q, tree.object(ii))]
        assert sorted(tree.collisions(q)) == brute
        first = tree.first_collision(q)
        assert (first == -1) if not brute else (first in brute)
    assert tree.collisions_batch(queries[2:3], num_threads=2) == [tree.collisions(queries[2])]

    p = rng.normal(size=d)
    assert tree.collisions(p) == tree.collisions(et.Point(p))
    pts = rng.normal(size=(5, d))
    assert tree.point_collisions_batch(pts) == [tree.collisions(x) for x in pts]

    brute_pairs = {(ii, jj) for ii in range(len(tree)) for jj in range(ii + 1, len(tree))
                   if et.intersects(tree.object(ii), tree.object(jj))}
    assert set(tree.self_collision_pairs()) == brute_pairs

    # Build options never change results
    for options in ({"fit": "from_children", "precompute": False, "num_threads": 1},
                    {"shape_iterations": 0}, {"shape_iterations": 60, "fit": "from_children"},
                    {"leaf_size": 6}):
        other = build(family, kind, random_objects(kind, 40, d, np.random.default_rng(1)), **options)
        assert sorted(other.collisions(queries[3])) == sorted(tree.collisions(queries[3]))
        assert set(other.self_collision_pairs()) == brute_pairs


def test_typed_lists_subscripting_and_errors():
    rng = np.random.default_rng(2)
    balls = [et.Ball(c, 0.2) for c in rng.normal(size=(30, 3))]
    tree = et.EllipsoidTree(balls)
    assert type(tree) is et.EllipsoidTree[et.Ball]
    assert isinstance(tree, et.EllipsoidTree)
    assert et.BallTree[et.Simplex]([]).size == 0
    tree_pts = et.AABBTree([et.Point(x) for x in rng.normal(size=(10, 2))])
    assert type(tree_pts) is et.AABBTree[et.Point] and tree_pts.points.shape == (10, 2)
    with pytest.raises(TypeError):
        et.AABBTree(rng.normal(size=(10, 2)))  # arrays are ambiguous
    with pytest.raises(ValueError):
        et.AABBTree([])  # nothing to infer the leaf type from
    with pytest.raises(ValueError):
        et.AABBTree(balls, fit="sideways")
    with pytest.raises(IndexError):
        tree.object(30)


def test_build_tau_and_rescale():
    rng = np.random.default_rng(3)
    mus, Sigmas = random_objects("ellipsoids", 60, 2, rng)
    tree = et.EllipsoidTree.from_ellipsoids(mus, Sigmas, tau=2.0)
    assert np.allclose(tree.object(0).Sigma, 4.0 * Sigmas[0])
    q = et.Ellipsoid(np.zeros(2), np.diag([0.3, 0.1]))
    fresh = et.AABBTree.from_ellipsoids(mus, Sigmas, tau=0.5)
    tree.rescale(0.25)
    assert sorted(tree.collisions(q)) == sorted(fresh.collisions(q))
    assert set(tree.self_collision_pairs()) == set(fresh.self_collision_pairs())
    with pytest.raises(ValueError):
        et.AABBTree.from_points(rng.normal(size=(5, 2)), tau=2.0)  # tau only for ellipsoid/ball leaves


def test_point_cloud_coverage_matches_numpy():
    rng = np.random.default_rng(2)
    pts = rng.uniform(-1.5, 1.5, size=(80, 2))
    cloud = et.BallTree.from_points(pts)
    S = rot(-0.4) @ np.diag([1.1**2, 0.35**2]) @ rot(-0.4).T
    mu = np.array([0.1, -0.1])
    covered = sorted(cloud.collisions(et.Ellipsoid(mu, S)))
    mask = np.einsum("nd,dk,nk->n", pts - mu, np.linalg.inv(S), pts - mu) <= 1.0
    assert covered == list(np.nonzero(mask)[0])


def test_kdtree_matches_numpy():
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(500, 3))
    tree = et.KDTree(pts)
    queries = rng.normal(size=(20, 3))

    inds, dsqs = tree.query(queries, 4)
    assert inds.shape == (20, 4) and dsqs.shape == (20, 4)
    for qq in range(20):
        brute = np.argsort(np.sum((pts - queries[qq]) ** 2, axis=1))[:4]
        assert list(inds[qq]) == list(brute)

    one_inds, one_dsqs = tree.query(queries[0], 4)
    assert one_inds.shape == (4,)
    assert list(one_inds) == list(inds[0])
    assert np.allclose(one_dsqs, dsqs[0])


def test_mesh_location_eval_and_closest():
    vertices, cells = unit_square_mesh(6)
    mesh = et.SimplexMesh(vertices, cells)
    assert mesh.num_cells == 72
    assert mesh.vertices.shape == (49, 2)
    assert mesh.cells.shape == (72, 3)

    rng = np.random.default_rng(4)
    pts = rng.uniform(0.05, 0.95, size=(30, 2))
    cell_inds, bary = mesh.locate_points(pts)
    assert bary.shape == (30, 3)
    for ii in range(30):
        assert cell_inds[ii] >= 0
        cell_vertices = vertices[cells[cell_inds[ii]]]
        assert np.allclose(bary[ii] @ cell_vertices, pts[ii], atol=1e-12)

    # CG1 reproduces linear functions exactly
    f = 1.5 * vertices[:, 0] - 0.7 * vertices[:, 1] + 0.25
    vals = mesh.eval_cg1(f, pts)
    assert np.allclose(vals, 1.5 * pts[:, 0] - 0.7 * pts[:, 1] + 0.25, atol=1e-10)

    outside = np.array([[1.4, 0.3], [-0.2, 1.3]])
    assert mesh.point_is_in_mesh(outside) == [False, False]
    cp = mesh.closest_points(outside)
    assert np.allclose(cp, np.clip(outside, 0.0, 1.0), atol=1e-10)

    E = et.Ellipsoid(np.array([0.5, 0.5]), np.diag([0.02, 0.005]))
    hit = sorted(mesh.cells_intersecting(E))
    tri_of = lambda cc: et.Simplex(vertices[cells[cc]])
    brute = [cc for cc in range(mesh.num_cells)
             if et.intersects(E, tri_of(cc))]
    assert hit == brute


def test_batches_partition_and_are_independent():
    rng = np.random.default_rng(5)
    n = 60
    mus = rng.normal(size=(n, 2))
    Sigmas = np.empty((n, 2, 2))
    for ii in range(n):
        R = rot(rng.uniform(0, np.pi))
        Sigmas[ii] = R @ np.diag([0.03, 0.008]) @ R.T
    tree = et.EllipsoidTree.from_ellipsoids(mus, Sigmas)

    batches = et.pick_batches(tree)
    flat = sorted(ii for batch in batches for ii in batch)
    assert flat == list(range(n))
    for batch in batches:
        for aa in range(len(batch)):
            for bb in range(aa + 1, len(batch)):
                assert not et.intersects(tree.object(batch[aa]), tree.object(batch[bb]))
    # Same objects in another tree type give the same batches
    assert et.pick_batches(et.AABBTree.from_ellipsoids(mus, Sigmas)) == batches
    assert et.pick_batches(tree, mus) == batches  # explicit anchors = centers


def test_collision_pairs_between_trees():
    vertices, cells = unit_square_mesh(4)
    sx_tree = et.AABBTree.from_mesh(vertices, cells)
    mus = np.array([[0.2, 0.2], [0.8, 0.7], [2.5, 2.5]])
    Sigmas = np.tile(np.diag([0.01, 0.01]), (3, 1, 1))
    tri_of = lambda cc: et.Simplex(vertices[cells[cc]])
    brute = {(cc, jj) for cc in range(len(sx_tree)) for jj in range(3)
             if et.intersects(tri_of(cc), et.Ellipsoid(mus[jj], Sigmas[jj]))}
    assert all(jj != 2 for (_, jj) in brute)  # the far ellipsoid touches nothing
    for family in FAMILIES:
        e_tree = family.from_ellipsoids(mus, Sigmas)
        assert set(et.collision_pairs(sx_tree, e_tree)) == brute
        assert {(b, a) for (a, b) in et.collision_pairs(e_tree, sx_tree)} == brute
        assert set(et.SimplexMesh(vertices, cells).cell_ellipsoid_pairs(e_tree)) == brute


def test_figure_and_drawing(tmp_path):
    fig = et.Figure()
    fig.add(et.Ellipsoid(np.zeros(2), np.diag([4.0, 1.0])),
            style=et.Style(fill=et.with_alpha(et.palette_color(0), 0.3)))
    fig.add(et.AABB(np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    fig.add(et.Point(np.array([0.5, 0.5])))
    svg = fig.to_svg()
    assert "<svg" in svg and "<ellipse" in svg
    assert fig._repr_svg_().startswith("<svg")

    img = fig.render_rgb(300)
    assert img.dtype == np.uint8
    assert img.ndim == 3 and img.shape[2] == 3

    fig.save_svg(str(tmp_path / "fig.svg"))
    fig.save_png(str(tmp_path / "fig.png"), 300)
    assert (tmp_path / "fig.svg").exists()
    assert (tmp_path / "fig.png").read_bytes()[:4] == b"\x89PNG"

    # Tree drawing and the CG1 field renderer run end to end
    vertices, cells = unit_square_mesh(4)
    mesh = et.SimplexMesh(vertices, cells)
    fig2 = et.Figure()
    opts = et.FieldOptions()
    opts.wireframe = True
    et.draw_cg1_field(fig2, mesh, vertices[:, 0].copy(), opts)
    et.draw_tree(fig2, mesh.cell_tree)
    assert "<polygon" in fig2.to_svg()
    opts2 = et.DrawTreeOptions()
    opts2.leaf_volumes = True
    opts2.node_boxes = True
    et.draw_tree(fig2, et.EllipsoidTree.from_points(vertices), opts2)
    assert "<ellipse" in fig2.to_svg()

    kd = et.KDTree(np.random.default_rng(6).uniform(size=(30, 2)), block_size=1)
    fig3 = et.Figure()
    et.draw_kdtree(fig3, kd)
    assert "<circle" in fig3.to_svg()


def test_simplex_and_sort_roundtrips():
    V = np.array([[0.0, 0.0], [2.0, 0.5], [1.0, 3.0]])
    assert np.allclose(et.Simplex(V).vertices, V)

    pts = np.random.default_rng(7).normal(size=(50, 2))
    order = et.geometric_sort(pts)
    assert sorted(order) == list(range(50))


def test_pairwise_distances():
    E = et.Ellipsoid(np.zeros(2), np.diag([4.0, 1.0]))
    B = et.Ball(np.array([5.0, 0.0]), 1.0)
    r = et.closest_points(E, B)
    assert isinstance(r, et.DistanceResult)
    assert abs(r.distance - 2.0) < 1e-12 and r.bound <= r.distance
    assert np.allclose(r.a_point, [2.0, 0.0]) and np.allclose(r.b_point, [4.0, 0.0])
    assert et.closest_distance(E, et.Ball(np.array([3.0, 0.0]), 1.0)) == 0.0  # exact tangency
    assert et.closest_distance(et.Segment(np.zeros(2), np.ones(2)),
                               et.Segment(np.array([2.0, 0.0]), np.array([3.0, -1.0]))) == pytest.approx(np.sqrt(2.0))
    f = et.farthest_points(et.Point(np.array([5.0, 0.0])), E)
    assert abs(f.distance - 7.0) < 1e-12 and f.bound >= f.distance
    assert et.farthest_distance(E, et.Simplex(np.array([[3.0, 0.0], [4.0, 0.0], [3.0, 1.0]]))) == pytest.approx(
        max(et.farthest_distance(et.Point(v), E) for v in ([3.0, 0.0], [4.0, 0.0], [3.0, 1.0])))
    raw = et.closest_points(E, et.Simplex(np.array([[3.0, 2.0], [4.0, 0.5], [3.0, 1.0]])), polish=False, tolerance=1e-10)
    assert raw.bound <= raw.distance
    with pytest.raises(TypeError, match="not supported"):
        et.farthest_points(E, et.AABB(np.zeros(2), np.ones(2)))
    with pytest.raises(TypeError, match="not supported"):
        et.farthest_distance(E, E)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_tree_distances_match_brute_force(family, kind):
    rng = np.random.default_rng(5)
    d = 2
    tree = build(family, kind, random_objects(kind, 40, d, rng))
    queries = [et.Point(3.0 * rng.normal(size=d)), et.Ball(3.0 * rng.normal(size=d), 0.4),
               et.Simplex(3.0 + rng.normal(size=(3, d))), et.Segment(rng.normal(size=d), 4.0 + rng.normal(size=d))]
    for q in queries:
        dists = [et.closest_distance(q, tree.object(i)) for i in range(len(tree))]
        r = tree.closest(q)
        assert isinstance(r, et.ObjectDistance)
        assert r.distance == pytest.approx(min(dists), abs=1e-9)
        assert dists[r.index] == pytest.approx(r.distance, abs=1e-9)
        ks = tree.closest_k(q, 5)
        assert [x.distance for x in ks] == pytest.approx(sorted(dists)[:5], abs=1e-9)
        far = [et.farthest_distance(q, tree.object(i)) for i in range(len(tree))]
        assert tree.farthest(q).distance == pytest.approx(max(far), abs=1e-9)
    p = 3.0 * rng.normal(size=d)
    assert tree.closest(p).index == tree.closest(et.Point(p)).index
    pts = 3.0 * rng.normal(size=(6, d))
    batch = tree.point_closest_batch(pts)
    assert isinstance(batch, et.DistanceBatch) and batch.query_point.shape == (6, d)
    assert list(batch.index) == [tree.closest(x).index for x in pts]
    fb = tree.farthest_batch(queries[1:2])
    assert fb.distance[0] == tree.farthest(queries[1]).distance
    if kind == "ellipsoids":
        with pytest.raises(TypeError, match="not supported"):
            tree.farthest(et.Ellipsoid(np.zeros(d), np.eye(d)))


def test_tree_pair_distances():
    rng = np.random.default_rng(6)
    A = et.EllipsoidTree.from_ellipsoids(*random_objects("ellipsoids", 30, 2, rng))
    B = et.AABBTree.from_points(5.0 + rng.normal(size=(25, 2)))
    cp = et.closest_pair(A, B)
    assert isinstance(cp, et.PairDistance)
    brute = min((et.closest_distance(A.object(i), B.object(j)), i, j) for i in range(30) for j in range(25))
    assert (cp.index_a, cp.index_b) == brute[1:] and cp.distance == pytest.approx(brute[0], abs=1e-9)
    fp = et.farthest_pair(B, A)
    fbrute = max(et.farthest_distance(B.object(i), A.object(j)) for i in range(25) for j in range(30))
    assert fp.distance == pytest.approx(fbrute, abs=1e-9)
    sp = et.self_closest_pair(B)
    sbrute = min((et.closest_distance(B.object(i), B.object(j)), i, j) for i in range(25) for j in range(i + 1, 25))
    assert (sp.index_a, sp.index_b) == sbrute[1:]
    with pytest.raises(TypeError, match="not supported"):
        et.farthest_pair(A, A)
