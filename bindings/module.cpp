// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
//
// Python module entry point. The compiled tree classes (one per leaf type and
// node family, e.g. _EllipsoidTree_Simplex) are bound in their own translation
// units; the public classes AABBTree, BallTree and EllipsoidTree are defined
// below in Python. The user picks the tree type by naming its class; the
// leaf type comes from the objects given (or from the from_* constructor
// used), never from guessing at array shapes.

#include <pybind11/eval.h>

#include "common.hpp"

namespace {

const char* python_layer = R"PY(
import abc as _abc
import numpy as _np


class _TreeFamily(_abc.ABC):
    """Base of the public tree classes; see AABBTree, BallTree, EllipsoidTree."""

    _concrete = None  # leaf type -> compiled class

    def __new__(cls, objects, **options):
        if cls._concrete is None:
            raise TypeError("use AABBTree, BallTree or EllipsoidTree")
        if isinstance(objects, _np.ndarray):
            raise TypeError(
                f"{cls.__name__}(array) is ambiguous; use {cls.__name__}.from_points, "
                "from_boxes, from_balls, from_ellipsoids or from_mesh")
        objects = list(objects)
        if not objects:
            raise ValueError(
                f"cannot infer the leaf type of an empty list; use {cls.__name__}[LeafType]([])")
        leaf = type(objects[0])
        if leaf not in cls._concrete:
            raise TypeError(f"{cls.__name__}: unsupported leaf type {leaf.__name__}")
        if leaf is Point:
            return cls._concrete[Point](_np.array([p.x for p in objects]), **options)
        return cls._concrete[leaf](objects, **options)

    def __class_getitem__(cls, leaf):
        """The compiled class for one leaf type, e.g. EllipsoidTree[Simplex]."""
        return cls._concrete[leaf]

    @classmethod
    def from_points(cls, points, **options):
        """Tree over points given as rows of an (n, d) array."""
        return cls._concrete[Point](points, **options)

    @classmethod
    def from_boxes(cls, lo, hi, **options):
        """Tree over axis-aligned boxes with corners given as rows of (n, d) arrays."""
        return cls._concrete[AABB](_boxes_from_rows(lo, hi), **options)

    @classmethod
    def from_balls(cls, centers, radii, **options):
        """Tree over balls: centers as rows (n, d), radii (n,)."""
        return cls._concrete[Ball](_balls_from_rows(centers, radii), **options)

    @classmethod
    def from_ellipsoids(cls, mus, Sigmas, **options):
        """Tree over ellipsoids: centers as rows (n, d), shapes stacked (n, d, d)."""
        return cls._concrete[Ellipsoid](_ellipsoids_from_arrays(mus, Sigmas), **options)

    @classmethod
    def from_mesh(cls, vertices, cells, **options):
        """Tree over mesh cells: vertices as rows (nv, d), cells as rows of vertex indices (nc, K)."""
        return cls._concrete[Simplex](_simplices_from_mesh(vertices, cells), **options)


class AABBTree(_TreeFamily):
    """Tree whose internal nodes are axis-aligned boxes, over leaves of one type.

    Build options (keywords): fit ('from_leaves' | 'from_children'),
    relative_padding, precompute, tau, shape_regularization, shape_iterations,
    num_threads, leaf_size. shape_iterations (default 20) refines ball and
    ellipsoid nodes toward the smallest enclosing ball / minimum-volume
    ellipsoid; 0 gives the cheapest build. leaf_size is the most objects a
    leaf node holds (default 1).
    """


class BallTree(_TreeFamily):
    """Tree whose internal nodes are balls, over leaves of one type (see AABBTree for options)."""


class EllipsoidTree(_TreeFamily):
    """Tree whose internal nodes are ellipsoids, over leaves of one type (see AABBTree for options)."""


for _family in (AABBTree, BallTree, EllipsoidTree):
    _family._concrete = {
        _leaf: globals()[f"_{_family.__name__}_{_leaf.__name__}"]
        for _leaf in (Point, AABB, Ball, Ellipsoid, Simplex)
    }
    for _cls in _family._concrete.values():
        _family.register(_cls)
del _family, _cls


def collision_pairs(a, b, num_threads=0):
    """Every intersecting pair (i, j) between the objects of trees a and b (any tree types),
    in unspecified order. num_threads=0 uses all cores."""
    return a._collision_pairs(b, num_threads=num_threads)


def closest_pair(a, b, **options):
    """Closest pair between the objects of trees a and b: a PairDistance (index_a, index_b, distance,
    bound, point_a, point_b). Options: tolerance, max_iterations, polish, num_threads."""
    return a._closest_pair(b, **options)


def farthest_pair(a, b, **options):
    """Farthest pair between the objects of trees a and b (not for AABB-Ellipsoid or Ellipsoid-Ellipsoid leaves)."""
    if not hasattr(a, "_farthest_pair"):
        raise TypeError(f"farthest_pair is not supported for {a!r} and {b!r}")
    try:
        return a._farthest_pair(b, **options)
    except TypeError as err:
        if "incompatible function arguments" in str(err):
            raise TypeError(
                f"farthest_pair is not supported for {a!r} and {b!r}: AABB-Ellipsoid and "
                "Ellipsoid-Ellipsoid leaves have no robust exact method") from None
        raise


def self_closest_pair(tree, **options):
    """Closest pair (i, j), i < j, of distinct objects within one tree (index_a = -1 if fewer than two)."""
    return tree._self_closest_pair(**options)
)PY";

} // end anonymous namespace

PYBIND11_MODULE(ellipsoid_tree, m)
{
    m.doc() = "ellipsoid_tree: exact intersection tests, distances, and bounding volume hierarchies.\n\n"
              "Trees are named by their node volumes (AABBTree, BallTree, EllipsoidTree) and\n"
              "hold leaves of one type (Point, AABB, Ball, Ellipsoid, Simplex).\n"
              "Array convention: points are rows — point sets are (n, d), simplex\n"
              "vertices (K, d), mesh cells (num_cells, d+1). An Ellipsoid is the set\n"
              "{x : (x - mu)^T Sigma^{-1} (x - mu) <= 1}; an optional tau scales it.";
    m.attr("__version__") = py::str(std::to_string(ELLIPSOID_TREE_VERSION_MAJOR) + "."
                                    + std::to_string(ELLIPSOID_TREE_VERSION_MINOR) + "."
                                    + std::to_string(ELLIPSOID_TREE_VERSION_PATCH));

    etpy::bind_geometry(m);
    etpy::bind_misc(m); // plot option classes are default arguments of the tree functions
    etpy::bind_aabb_trees(m);
    etpy::bind_ball_trees(m);
    etpy::bind_ellipsoid_trees(m);
    etpy::bind_pairs_aabb_aabb(m);
    etpy::bind_pairs_aabb_ball(m);
    etpy::bind_pairs_aabb_ellipsoid(m);
    etpy::bind_pairs_ball_aabb(m);
    etpy::bind_pairs_ball_ball(m);
    etpy::bind_pairs_ball_ellipsoid(m);
    etpy::bind_pairs_ellipsoid_aabb(m);
    etpy::bind_pairs_ellipsoid_ball(m);
    etpy::bind_pairs_ellipsoid_ellipsoid(m);

    py::exec(python_layer, m.attr("__dict__"));
}
