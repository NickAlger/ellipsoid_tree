#include "workloads.hpp"
using namespace ellipsoid_tree::detail;
template <class Tree, class Q> void count(const char* name, const Tree& T, const std::vector<Q>& qs) {
    long nodes = 0, leaves = 0, hits = 0;
    for (auto& q : qs) {
        PreparedQuery<Q> pq(q, T.options().relative_padding);
        pq.with_ref([&](const auto& qr) {
            T.bvh().visit([&](int b) { ++nodes;
                if (!boxes_overlap(pq.lo, pq.hi, T.bvh().node_lo(b), T.bvh().node_hi(b))) return false;
                if (T.bvh().is_leaf(b)) return true;
                return T.bvh().with_node_volume(b, [&](const auto& nr) { return node_test(qr, nr); }); },
              [&](int e) { ++leaves; hits += T.with_leaf_ref(e, [&](const auto& lr) { return kernel(qr, lr); }); return true; });
            return 0; });
    }
    double m = qs.size();
    std::printf("%-28s N=%d: node tests/q %.1f  leaf kernels/q %.2f  hits/q %.2f  depth~%.1f\n", name, T.size(), nodes / m, leaves / m, hits / m, std::log2(double(T.size())));
}
int main() {
    for (int d : {2, 3}) for (int N : {10000, 100000, 1000000}) {
        auto S = kuhn_mesh(d, N, 1); AABBTree<Simplex> TS(S);
        auto P = random_point_objs(d, 20000, 7);
        count("AABB<Simplex> point", TS, P);
        auto E = random_ellipsoids(d, N, 1);
        AABBTree<Ellipsoid> TE(E);
        count("AABB<Ellipsoid> point", TE, P);
        auto Q = random_ellipsoids(d, 5000, 9, std::pow(5000.0 / N, 1.0 / d));
        count("AABB<Ellipsoid> ellipsoid", TE, Q);
        if (N <= 100000) { BallTree<Ellipsoid> TB(E); count("Ball<Ellipsoid> ellipsoid", TB, Q);
          EllipsoidTree<Ellipsoid> TEE(E); count("Ellipsoid<Ellipsoid> ellipsoid", TEE, Q); }
    }
}
