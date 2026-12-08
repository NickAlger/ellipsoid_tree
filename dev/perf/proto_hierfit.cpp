// Prototype: ball-node fit with a branch-and-bound farthest oracle over the
// node's already-fitted subtree (bottom-up), versus the library's flat scan.
#include "workloads.hpp"
#include <queue>
using namespace ellipsoid_tree::detail;
long g_visits = 0;
template <class Tree>
void hier_fit(const Tree& T, Eigen::MatrixXd& C, Eigen::VectorXd& R, int iters) {
    const auto& H = T.bvh(); const int nn = H.num_nodes(), d = H.dim();
    C.resize(d, nn); R.resize(nn);
    const double pad = H.options().relative_padding;
    for (int b = nn - 1; b >= 0; --b) {
        // farthest point over the leaves under b from c: best-first over the subtree
        auto oracle = [&](const Eigen::VectorXd& c) {
            using E = std::pair<double, int>; std::priority_queue<E> pq;
            auto ub = [&](int m) {
                if (H.is_leaf(m)) return T.with_leaf_ref(H.external_index(m), [&](const auto& r) { return farthest_squared_cheap(r, c); });
                double rb = (C.col(m) - c).norm() + R(m);
                return std::min(rb * rb, farthest_squared(AABBRef{H.node_lo(m), H.node_hi(m)}, c));
            };
            pq.emplace(ub(b), b); FarthestPoint best{-1.0, Eigen::VectorXd()};
            while (!pq.empty() && pq.top().first > best.value) {
                int m = pq.top().second; pq.pop(); ++g_visits;
                if (H.is_leaf(m)) {
                    FarthestPoint fp = T.with_leaf_ref(H.external_index(m), [&](const auto& r) { return farthest_point(r, c); });
                    if (fp.value > best.value) best = std::move(fp);
                } else { pq.emplace(ub(2*m+1), 2*m+1); pq.emplace(ub(2*m+2), 2*m+2); }
            }
            return best;
        };
        Eigen::VectorXd box_center = 0.5 * (H.node_lo(b) + H.node_hi(b));
        Eigen::VectorXd best_c = box_center; double best_r2 = oracle(best_c).value;
        if (iters > 0 && !H.is_leaf(b)) {
            const Eigen::VectorXd ref = box_center;
            AtomMeasure mu; mu.add(oracle(ref).x - ref, 1.0);
            Eigen::VectorXd m1, fw_c; double fw_D = std::numeric_limits<double>::infinity();
            for (int it = 0; it < iters; ++it) {
                double s2 = 0; mu.first_moment(d, m1);
                for (size_t j = 0; j < mu.x.size(); ++j) s2 += mu.w[j] * mu.x[j].squaredNorm();
                const double phi = std::max(s2 - m1.squaredNorm(), 0.0);
                const Eigen::VectorXd c = ref + m1; const FarthestPoint fp = oracle(c); const double D = fp.value;
                if (D < fw_D) { fw_D = D; fw_c = c; }
                if (!(D > phi * (1.0 + kShapeTolerance))) break;
                int jmin = -1; double dmin = std::numeric_limits<double>::infinity();
                for (size_t j = 0; j < mu.x.size(); ++j) { double dj = (mu.x[j] - m1).squaredNorm(); if (dj < dmin) { dmin = dj; jmin = j; } }
                const double gt = phi > 0 ? D / phi - 1.0 : std::numeric_limits<double>::infinity(), ga = phi > 0 ? 1.0 - dmin / phi : 0.0;
                if (gt >= ga || mu.x.size() < 2) { double a = 0.5 * (1.0 - phi / D); mu.scale(1 - a); mu.add(fp.x - ref, a); }
                else { double cap = mu.w[jmin] / (1 - mu.w[jmin]); double beta = dmin > 0 ? std::min((phi - dmin) / (2 * dmin), cap) : cap; mu.away(jmin, beta, cap); }
            }
            if (fw_c.size() > 0 && fw_D < best_r2) { double r2 = oracle(fw_c).value; if (r2 < best_r2) { best_r2 = r2; best_c = fw_c; } }
        }
        C.col(b) = best_c; R(b) = padded_radius(best_c, std::sqrt(best_r2), pad);
    }
}
int main() {
    for (int d : {2, 3}) for (int N : {10000, 100000, 1000000}) {
        auto E = random_ellipsoids(d, N, 1);
        BuildOptions bo; bo.num_threads = 1;
        double tlib = -1; Eigen::VectorXd Rlib;
        if (N <= 100000) { Timer t; BallTree<Ellipsoid> TB(E, bo); tlib = t.s(); Rlib = TB.bvh().volume_store().radius; }
        AABBTree<Ellipsoid> TA(E, bo);  // same topology & boxes
        Eigen::MatrixXd C; Eigen::VectorXd R; g_visits = 0;
        Timer t2; hier_fit(TA, C, R, 20); double th = t2.s();
        double maxrel = 0; if (Rlib.size()) for (int b = 0; b < R.size(); ++b) maxrel = std::max(maxrel, std::abs(R(b) - Rlib(b)) / Rlib(b));
        std::printf("d=%d N=%d Ball<Ellipsoid> fit: library %.3fs, B&B oracle %.3fs (visits/node %.0f), max rel radius diff %.1e\n", d, N, tlib, th, double(g_visits) / (2 * N), maxrel);
    }
}
