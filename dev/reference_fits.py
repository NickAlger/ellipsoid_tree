# SPDX-License-Identifier: MIT
"""Exact optimal bounding volumes for the fixed test configurations of
tests/test_volume_fits.cpp, by convex optimization (Boyd & Vandenberghe,
Convex Optimization, 2004, section 8.4.1).

- Smallest ball containing ellipsoids: an SDP via the S-procedure (exact for
  one quadratic constraint per ellipsoid).
- Minimum-volume (Lowner-John) ellipsoid containing ellipsoids: with
  E = {x : ||A x + b|| <= 1}, X = A^2 and bt = A b, containment of
  {x : x^T Ai x + 2 bi^T x + ci <= 0} is the LMI
      [[X - t Ai,  bt - t bi,  0 ],
       [(.)^T,    -1 - t ci,   bt^T],
       [0,         bt,        -X ]]  <<  0,   t >= 0,
  and log det X is maximized. Polytope leaves (points, boxes, simplices) are
  covered by covering their vertices: ||A v + b|| <= 1.

The printed numbers are pasted into the C++ test as fixtures. Requires
numpy and cvxpy (with the Clarabel solver).

Usage:  python3 dev/reference_fits.py
"""

import itertools

import cvxpy as cp
import numpy as np


def rot2(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


# ---- fixed configurations (keep in sync with tests/test_volume_fits.cpp) ----

ELLIPSOIDS_2D = [  # (mu, Sigma)
    (np.array([0.0, 0.0]), rot2(0.3) @ np.diag([1.0, 0.04]) @ rot2(0.3).T),
    (np.array([2.0, 0.5]), rot2(1.2) @ np.diag([0.25, 0.09]) @ rot2(1.2).T),
    (np.array([0.5, 2.0]), rot2(-0.7) @ np.diag([0.64, 0.01]) @ rot2(-0.7).T),
    (np.array([3.0, 2.5]), np.diag([0.04, 0.36])),
]

ELLIPSOIDS_3D = [
    (np.array([0.0, 0.0, 0.0]), np.diag([1.0, 0.09, 0.04])),
    (np.array([1.5, 0.5, -0.5]), np.diag([0.04, 0.49, 0.09])),
    (np.array([0.5, 2.0, 0.5]), np.diag([0.16, 0.04, 0.64])),
    (np.array([-1.0, 1.0, 1.5]), np.array([[0.3, 0.1, 0.0], [0.1, 0.2, 0.05], [0.0, 0.05, 0.1]])),
    (np.array([1.0, -1.0, 1.0]), np.diag([0.25, 0.25, 0.01])),
]

BALLS_2D = [  # (center, radius)
    (np.array([0.0, 0.0]), 0.5),
    (np.array([3.0, 0.0]), 1.0),
    (np.array([1.0, 2.5]), 0.25),
    (np.array([2.0, 1.0]), 0.75),
]

POINTS_2D = np.array([[0.0, 0.0], [2.0, 0.3], [1.0, 1.8], [-0.5, 1.0], [2.5, 2.0], [0.7, -0.6], [1.6, 1.0]])

BOXES_2D = [  # (lo, hi)
    (np.array([0.0, 0.0]), np.array([1.0, 0.5])),
    (np.array([2.0, 1.0]), np.array([2.5, 3.0])),
    (np.array([-1.0, 2.0]), np.array([0.0, 2.2])),
]

SIMPLICES_3D = [  # vertices as rows
    np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float),
    np.array([[2, 2, 0], [3, 2, 0.5], [2, 3, 0], [2.5, 2.5, 1.5]], dtype=float),
    np.array([[-1, 2, 1], [0, 2, 2], [-1, 3, 1.5], [-0.5, 2.5, 0.5]], dtype=float),
]


# ---- solvers ----

def quadric(mu, Sigma):
    """{x : x^T Ai x + 2 bi^T x + ci <= 0} for the ellipsoid (mu, Sigma)."""
    Ai = np.linalg.inv(Sigma)
    return Ai, -Ai @ mu, mu @ Ai @ mu - 1.0


def lowner_john(ellipsoids, vertices):
    """Minimum-volume ellipsoid containing ellipsoids [(mu, Sigma)] and points (rows)."""
    n = (ellipsoids[0][0] if ellipsoids else vertices[0]).shape[0]
    X = cp.Variable((n, n), symmetric=True)
    bt = cp.Variable(n)
    cons = [X >> 0]
    for mu, Sigma in ellipsoids:
        Ai, bi, ci = quadric(mu, Sigma)
        t = cp.Variable(nonneg=True)
        col = cp.reshape(bt - t * bi, (n, 1), order="F")
        btc = cp.reshape(bt, (n, 1), order="F")
        M = cp.bmat([
            [X - t * Ai, col, np.zeros((n, n))],
            [col.T, cp.reshape(-1.0 - t * ci, (1, 1), order="F"), btc.T],
            [np.zeros((n, n)), btc, -X],
        ])
        cons.append(M << 0)
    if len(vertices):
        # For vertices use the A-parametrization: ||A v + b|| <= 1 is convex in (A, b);
        # solved separately (the two parametrizations are not mixed here).
        assert not ellipsoids
        A = cp.Variable((n, n), symmetric=True)
        b = cp.Variable(n)
        cons = [cp.norm(A @ v + b) <= 1 for v in vertices]
        prob = cp.Problem(cp.Maximize(cp.log_det(A)), cons)
        prob.solve(solver=cp.CLARABEL)
        Sigma = np.linalg.inv(A.value @ A.value)
        return 0.5 * np.log(np.linalg.det(Sigma))
    prob = cp.Problem(cp.Maximize(cp.log_det(X)), cons)
    prob.solve(solver=cp.CLARABEL)
    # Sigma = X^{-1}; volume ~ sqrt(det Sigma)
    return -0.5 * np.log(np.linalg.det(X.value))


def min_ball(ellipsoids, vertices):
    """Radius of the smallest ball containing ellipsoids [(mu, Sigma)] and points (rows)."""
    n = (ellipsoids[0][0] if ellipsoids else vertices[0]).shape[0]
    y = cp.Variable(n)
    rho = cp.Variable()
    cons = []
    for mu, Sigma in ellipsoids:  # the formulation of min_enclosing_ball (S-procedure)
        A = np.linalg.inv(Sigma)
        c = mu
        tau = cp.Variable(nonneg=True)
        v = cp.reshape(y - tau * (A @ c), (n, 1), order="F")
        yc = cp.reshape(y, (n, 1), order="F")
        M = cp.bmat([
            [tau * A - np.eye(n), v, np.zeros((n, n))],
            [v.T, cp.reshape(rho + tau * (c @ A @ c - 1.0), (1, 1), order="F"), yc.T],
            [np.zeros((n, n)), yc, np.eye(n)],
        ])
        cons.append(M >> 0)
    if len(vertices):
        r = cp.Variable()
        cons = [cp.norm(v - y) <= r for v in vertices]
        prob = cp.Problem(cp.Minimize(r), cons)
        prob.solve(solver=cp.CLARABEL)
        return float(r.value)
    prob = cp.Problem(cp.Minimize(rho), cons)
    prob.solve(solver=cp.CLARABEL)
    return float(np.sqrt(rho.value))


def box_vertices(boxes):
    out = []
    for lo, hi in boxes:
        for corner in itertools.product(*zip(lo, hi)):
            out.append(np.array(corner))
    return np.array(out)


def main():
    balls_as_ellipsoids = [(c, r * r * np.eye(2)) for c, r in BALLS_2D]
    simplex_vertices = np.vstack(SIMPLICES_3D)
    cases = [
        ("ellipsoids_2d", ELLIPSOIDS_2D, []),
        ("ellipsoids_3d", ELLIPSOIDS_3D, []),
        ("balls_2d", balls_as_ellipsoids, []),
        ("points_2d", [], POINTS_2D),
        ("boxes_2d", [], box_vertices(BOXES_2D)),
        ("simplices_3d", [], simplex_vertices),
    ]
    print("// name: log sqrt(det Sigma) of the Lowner-John ellipsoid, smallest ball radius")
    for name, ells, verts in cases:
        lv = lowner_john(ells, verts)
        rb = min_ball(ells, verts)
        print(f"{name:14s}  log_volume_factor = {lv:.10f}   ball_radius = {rb:.10f}")


if __name__ == "__main__":
    main()
