#include "workloads.hpp"
// Ellipsoids on a slanted, curved sheet in 3D (AABB-unfriendly).
std::vector<Ellipsoid> sheet(int N, unsigned seed, double hscale) {
    auto E = random_ellipsoids(3, N, seed, 1.0);
    std::mt19937 g(seed + 1); std::uniform_real_distribution<double> u(0, 1);
    double h = std::pow(double(N), -0.5) * hscale;   // 2D spacing on the sheet
    std::mt19937 gr(123); Eigen::Matrix3d R = random_rotation(3, gr);
    for (auto& e : E) {
        double s = u(g), t = u(g);
        Eigen::Vector3d p(s, t, 0.15 * std::sin(6 * s) * std::cos(4 * t));
        e.mu = R * p;
        Eigen::Matrix3d Q = random_rotation(3, g);
        Eigen::Vector3d ax(h * (0.4 + 1.2 * u(g)), h * (0.4 + 1.2 * u(g)), h * (0.4 + 1.2 * u(g)));
        e.Sigma = Q * ax.cwiseAbs2().asDiagonal() * Q.transpose();
    }
    return E;
}
template <class Tree> void run(const char* name, const std::vector<Ellipsoid>& E, const std::vector<Ellipsoid>& Q) {
    BuildOptions bo; bo.num_threads = 1;
    Timer tb; Tree T(E, bo); double b = tb.s();
    Timer tq; auto r = T.collisions_batch(Q, 1); double q = tq.s();
    Timer ts; auto p = T.self_collision_pairs(); double s = ts.s();
    size_t h = 0; for (auto& v : r) h += v.size();
    std::printf("%-22s build %.2fs  range %.1f us/q (hits %.1f)  self-pairs %.2fs (%zu)\n", name, b, 1e6 * q / Q.size(), double(h) / Q.size(), s, p.size());
}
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
    int N = 100000; auto E = sheet(N, 1, 1.0); auto Q = sheet(20000, 9, std::sqrt(20000.0 / N));
    std::vector<Ellipsoid> Qs(Q.begin(), Q.begin() + 3000);
    count("AABB sheet", AABBTree<Ellipsoid>(E), Qs); count("Ball sheet", BallTree<Ellipsoid>(E), Qs); count("Ellipsoid sheet", EllipsoidTree<Ellipsoid>(E), Qs);
}
