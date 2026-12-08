#!/usr/bin/env python3
"""Make an instrumented copy of include/ for the profiling tools.

    python3 instrument.py OUT_DIR [--kcert]

Patches (applied to the copy only, never to include/):
  * build-phase timers   ellipsoid_tree::g_phase[0..4] = prepare, topology,
                         leaf/internal boxes, fit, measure   (phases.cpp)
  * search counters      ellipsoid_tree::detail::g_cnt[0..3] = node bounds,
                         leaf evaluations, zero-distance leaves, leaves
                         rejected after a full evaluation   (counts2.cpp)
  * --kcert              prototype node test for ellipsoid nodes: one
                         evaluation of the Gilitschenski-Hanebeck function
                         K(s0) instead of the full kernel (review item C3)

Each patch asserts that its anchor text exists, so a failure means the
library changed and the anchor needs updating.
"""
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent.parent / "include"


def patch(path, old, new, count=1):
    s = path.read_text()
    assert old in s, f"{path.name}: anchor not found:\n{old[:120]}"
    path.write_text(s.replace(old, new, count))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = pathlib.Path(sys.argv[1]).resolve()
    kcert = "--kcert" in sys.argv[2:]
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SRC, out)
    et = out / "ellipsoid_tree"

    # ---- build-phase timers
    bvh = et / "bvh.hpp"
    patch(bvh, "namespace ellipsoid_tree {\n",
          "#include <chrono>\nnamespace ellipsoid_tree {\ninline double g_phase[8];\n"
          "inline double now_s(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}\n")
    patch(bvh, "        build_topology(leaves);\n        refit(leaves);",
          "        double t0=now_s(); build_topology(leaves); g_phase[1]+=now_s()-t0;\n        refit(leaves);")
    patch(bvh, "        // Leaf boxes, padded; internal boxes are exact unions of their children.",
          "        double t0=now_s();\n        // Leaf boxes, padded; internal boxes are exact unions of their children.")
    patch(bvh, "        detail::VolumeFamily<Volume>::fit(*this, leaves);\n",
          "        g_phase[2]+=now_s()-t0; t0=now_s();\n        detail::VolumeFamily<Volume>::fit(*this, leaves);\n"
          "        g_phase[3]+=now_s()-t0; t0=now_s();\n")
    patch(bvh, "            measure_(b) = detail::VolumeFamily<Volume>::measure(*this, b);\n        }\n",
          "            measure_(b) = detail::VolumeFamily<Volume>::measure(*this, b);\n        }\n        g_phase[4]+=now_s()-t0;\n")
    ot = et / "object_tree.hpp"
    patch(ot, "        leaves_.prepare(opts);\n",
          "        double t0=now_s(); leaves_.prepare(opts); g_phase[0]+=now_s()-t0;\n")

    # ---- distance-search counters
    ds = et / "detail" / "distance_search.hpp"
    patch(ds, "namespace ellipsoid_tree {\nnamespace detail {",
          "namespace ellipsoid_tree {\nnamespace detail {\ninline long g_cnt[6];")
    patch(ds, "        const double bound = node_bound(b);\n        if ( !prunable(bound) )",
          "        const double bound = node_bound(b); ++g_cnt[0];\n        if ( !prunable(bound) )")
    patch(ds, "            const int e = H.external_index(b);\n            DistanceResult r",
          "            const int e = H.external_index(b); ++g_cnt[1];\n            DistanceResult r")
    patch(ds, "            const double dist = r.distance;\n",
          "            const double dist = r.distance; if (dist == 0) ++g_cnt[2];"
          " if (static_cast<int>(best.size()) >= k && dist > best.back().distance) ++g_cnt[3];\n")

    # ---- K(s0) certificate at ellipsoid nodes (review item C3)
    if kcert:
        anchor = "inline bool node_test( const AABBRef&, const AABBRef& )    { return true; }"
        patch(ot, anchor, anchor + KCERT)
    print(f"instrumented headers in {out}" + (" (with K(s0) node test)" if kcert else ""))


KCERT = r'''
// Prototype (review C3): one-point Gilitschenski-Hanebeck certificate at ellipsoid nodes.
// K(s) = 1 - dmu^T [Sa/(1-s) + Sb/s]^{-1} dmu < 0 for any s proves disjointness.
// s0 = hb/(ha+hb), h_i = sqrt(dmu^T S_i dmu): never weaker than the center-line plane.
inline bool node_test( const EllipsoidRef& a, const EllipsoidRef& b ) {
    const int d = static_cast<int>(a.mu.size());
    if ( d > 4 ) return kernel(a, b);
    double Sa[16], Sb[16], M[16], dm[4], y[4];
    for ( int i = 0; i < d; ++i ) for ( int j = 0; j < d; ++j ) {
        double va = 0, vb = 0;
        for ( int k = 0; k < d; ++k ) { va += a.Q(i,k) * a.lambda(k) * a.Q(j,k); vb += b.Q(i,k) * b.lambda(k) * b.Q(j,k); }
        Sa[i*d+j] = va; Sb[i*d+j] = vb; }
    double ha = 0, hb = 0;
    for ( int i = 0; i < d; ++i ) dm[i] = b.mu(i) - a.mu(i);
    for ( int i = 0; i < d; ++i ) for ( int j = 0; j < d; ++j ) { ha += dm[i] * Sa[i*d+j] * dm[j]; hb += dm[i] * Sb[i*d+j] * dm[j]; }
    ha = std::sqrt(ha); hb = std::sqrt(hb);
    if ( !(ha + hb > 0) ) return true;
    const double s = std::min(std::max(hb / (ha + hb), 1e-6), 1.0 - 1e-6);
    for ( int i = 0; i < d * d; ++i ) M[i] = Sa[i] / (1 - s) + Sb[i] / s;
    double q = 0;
    for ( int j = 0; j < d; ++j ) {
        double v = M[j*d+j]; for ( int k = 0; k < j; ++k ) v -= M[j*d+k] * M[j*d+k];
        if ( !(v > 0) ) return true;
        v = std::sqrt(v); M[j*d+j] = v;
        for ( int i = j + 1; i < d; ++i ) { double w = M[i*d+j]; for ( int k = 0; k < j; ++k ) w -= M[i*d+k] * M[j*d+k]; M[i*d+j] = w / v; } }
    for ( int i = 0; i < d; ++i ) { double w = dm[i]; for ( int k = 0; k < i; ++k ) w -= M[i*d+k] * y[k]; y[i] = w / M[i*d+i]; q += y[i] * y[i]; }
    return q <= 1.0;   // K(s0) >= 0: cannot certify disjointness, descend
}'''

if __name__ == "__main__":
    main()
