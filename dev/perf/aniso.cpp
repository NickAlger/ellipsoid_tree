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
int main() {
    int N = 100000; auto E = sheet(N, 1, 1.0); auto Q = sheet(20000, 9, std::sqrt(20000.0 / N));
    run<AABBTree<Ellipsoid>>("AABB<Ellipsoid>", E, Q);
    run<BallTree<Ellipsoid>>("Ball<Ellipsoid>", E, Q);
    run<EllipsoidTree<Ellipsoid>>("Ellipsoid<Ellipsoid>", E, Q);
}
