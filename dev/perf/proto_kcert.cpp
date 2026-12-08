// Point 3: an ellipsoid node test that stays an ellipsoid test, but is cheap.
// K(s) = 1 - dmu^T [Sa/(1-s) + Sb/s]^{-1} dmu; K(s) < 0 for any s certifies disjointness.
#include "workloads.hpp"
using namespace ellipsoid_tree::detail;
template <class F> double ns_per(F&& f, int reps) { Timer t; double acc = 0; for (int r = 0; r < reps; ++r) acc += f(r); volatile double s = acc; (void)s; return 1e9 * t.s() / reps; }
// runtime-d, allocation-free: Sigma reconstructed from Q, lambda (as stored by the tree)
struct KC {
    double M[16], y[4]; int d;
    double K(const double* dmu, const double* Sa, const double* Sb, double s) {
        for (int i = 0; i < d * d; ++i) M[i] = Sa[i] / (1 - s) + Sb[i] / s;
        // Cholesky in place (lower), then solve L y = dmu, K = 1 - |y|^2
        for (int j = 0; j < d; ++j) { double v = M[j*d+j]; for (int k = 0; k < j; ++k) v -= M[j*d+k] * M[j*d+k]; if (!(v > 0)) return 1.0; v = std::sqrt(v); M[j*d+j] = v;
            for (int i = j + 1; i < d; ++i) { double w = M[i*d+j]; for (int k = 0; k < j; ++k) w -= M[i*d+k] * M[j*d+k]; M[i*d+j] = w / v; } }
        double q = 0; for (int i = 0; i < d; ++i) { double w = dmu[i]; for (int k = 0; k < i; ++k) w -= M[i*d+k] * y[k]; y[i] = w / M[i*d+i]; q += y[i] * y[i]; }
        return 1.0 - q; }
    // s from the support ratio along the center line, optionally refined by a few golden-section steps
    bool separated(const double* mua, const double* Sa, const double* mub, const double* Sb, int refine) {
        double dmu[4], ha = 0, hb = 0, nn = 0;
        for (int i = 0; i < d; ++i) dmu[i] = mub[i] - mua[i];
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) { ha += dmu[i] * Sa[i*d+j] * dmu[j]; hb += dmu[i] * Sb[i*d+j] * dmu[j]; }
        ha = std::sqrt(ha); hb = std::sqrt(hb); if (!(ha + hb > 0)) return false;
        double s = std::min(std::max(hb / (ha + hb), 1e-6), 1 - 1e-6);
        double k = K(dmu, Sa, Sb, s); if (k < 0) return true;
        if (refine == 0) return false;
        // golden-section on [0,1] around s (K is convex in s for this family? we only need any negative value)
        double a = 0, b = 1; const double g = 0.381966;
        double x1 = a + g * (b - a), x2 = b - g * (b - a), f1 = K(dmu, Sa, Sb, x1), f2 = K(dmu, Sa, Sb, x2);
        for (int it = 0; it < refine; ++it) { if (f1 < 0 || f2 < 0) return true;
            if (f1 < f2) { b = x2; x2 = x1; f2 = f1; x1 = a + g * (b - a); f1 = K(dmu, Sa, Sb, x1); }
            else { a = x1; x1 = x2; f1 = f2; x2 = b - g * (b - a); f2 = K(dmu, Sa, Sb, x2); } }
        return f1 < 0 || f2 < 0; }
};
template <class Tree> void run(const char* name, const Tree& T, const std::vector<Ellipsoid>& Q, int d) {
    long tested = 0, plane = 0, exact = 0, k0 = 0, k4 = 0, k8 = 0, bad = 0;
    KC kc; kc.d = d;
    std::vector<std::array<double, 25>> buf;
    for (auto& q : Q) {
        PreparedQuery<Ellipsoid> pq(q, T.options().relative_padding);
        pq.with_ref([&](const auto& qr) {
            Eigen::MatrixXd Sq = qr.Q * qr.lambda.asDiagonal() * qr.Q.transpose();
            T.bvh().visit([&](int b) {
                if (!boxes_overlap(pq.lo, pq.hi, T.bvh().node_lo(b), T.bvh().node_hi(b))) return false;
                if (T.bvh().is_leaf(b)) return true;
                ++tested;
                return T.bvh().with_node_volume(b, [&](const auto& nr) {
                    Eigen::MatrixXd Sn = nr.Q * nr.lambda.asDiagonal() * nr.Q.transpose();
                    Eigen::VectorXd u = nr.mu - qr.mu;
                    bool ps = u.squaredNorm() > ellipsoid_support(qr, u) + ellipsoid_support(nr, u);
                    bool hit = kernel(qr, nr);
                    bool c0 = kc.separated(qr.mu.data(), Sq.data(), nr.mu.data(), Sn.data(), 0);
                    bool c4 = kc.separated(qr.mu.data(), Sq.data(), nr.mu.data(), Sn.data(), 4);
                    bool c8 = kc.separated(qr.mu.data(), Sq.data(), nr.mu.data(), Sn.data(), 8);
                    plane += ps; exact += !hit; k0 += c0; k4 += c4; k8 += c8; bad += (c8 && hit) || (c0 && hit);
                    return hit; }); },
              [&](int) { return true; });
            return 0; });
    }
    double m = Q.size();
    std::printf("%s d=%d: node tests past box %.1f/q; pruned by plane %.1f, K(s0) %.1f, K + 4 golden steps %.1f, + 8 steps %.1f, exact %.1f  (unsound %ld)\n",
        name, d, tested / m, plane / m, k0 / m, k4 / m, k8 / m, exact / m, bad);
}
int main() {
    for (int d : {2, 3}) {
        int N = 100000; auto E = random_ellipsoids(d, N, 1); auto Q = random_ellipsoids(d, 3000, 9, std::pow(3000.0 / N, 1.0 / d));
        run("Ellipsoid tree, uniform", EllipsoidTree<Ellipsoid>(E), Q, d);
        // cost per test
        std::vector<Eigen::MatrixXd> S; for (auto& e : E) S.push_back(e.Sigma);
        KC kc; kc.d = d; int n = 4096;
        std::vector<EllipsoidEigen> EE; for (int i = 0; i < n; ++i) EE.push_back(ellipsoid_eigen(E[i]));
        std::printf("   cost per node test: exact kernel %.0f ns | K(s0) %.0f ns | K + 4 steps %.0f ns | plane %.0f ns\n",
            ns_per([&](int r) { return kernel(EE[r % n].ref(), EE[(r * 7 + 1) % n].ref()); }, 200000),
            ns_per([&](int r) { int a = r % n, b = (r * 7 + 1) % n; return kc.separated(E[a].mu.data(), S[a].data(), E[b].mu.data(), S[b].data(), 0); }, 2000000),
            ns_per([&](int r) { int a = r % n, b = (r * 7 + 1) % n; return kc.separated(E[a].mu.data(), S[a].data(), E[b].mu.data(), S[b].data(), 4); }, 2000000),
            ns_per([&](int r) { auto A = EE[r % n].ref(), B = EE[(r * 7 + 1) % n].ref(); Eigen::VectorXd u = B.mu - A.mu; return u.squaredNorm() > ellipsoid_support(A, u) + ellipsoid_support(B, u); }, 2000000));
    }
}
