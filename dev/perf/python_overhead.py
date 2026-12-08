"""Python-side overhead: wrapping objects, batch result conversion, per-call loops.

Compare the printed per-query times with the C++ harness, e.g.
    build/b_AABB_Ellipsoid pointloc 3 200000 100000 2
Set ET_PY_PATH to the directory holding the built extension module if it is
not importable already (default: ../../build-py/bindings).
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.environ.get("ET_PY_PATH", os.path.join(os.path.dirname(__file__), "../../build-py/bindings")))
import ellipsoid_tree as et

rng = np.random.default_rng(0)
N, d = 200000, 3
h = N ** (-1 / d)
mus = rng.random((N, d))
Sig = np.empty((N, d, d))
for i in range(N):
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Sig[i] = Q @ np.diag((h * rng.uniform(0.4, 1.6, d)) ** 2) @ Q.T

t = time.perf_counter(); ells = [et.Ellipsoid(mus[i], Sig[i]) for i in range(N)]; t_wrap = time.perf_counter() - t
t = time.perf_counter(); T = et.AABBTree(ells); t_build = time.perf_counter() - t
X = rng.random((100000, d))
t = time.perf_counter(); T.point_collisions_batch(X); t_batch = time.perf_counter() - t
t = time.perf_counter(); [T.first_collision(x) for x in X[:20000]]; t_loop = time.perf_counter() - t
print(f"wrap {N} Ellipsoid objects: {t_wrap:.2f}s ({1e6 * t_wrap / N:.2f} us each)")
print(f"build AABBTree from list: {t_build:.2f}s")
print(f"point_collisions_batch: {1e6 * t_batch / len(X):.2f} us/query (default threads)")
print(f"per-call first_collision loop: {1e6 * t_loop / 2e4:.2f} us/query")
