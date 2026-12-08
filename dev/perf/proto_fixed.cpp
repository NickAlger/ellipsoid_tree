// Prototype: fixed-dimension versions of hot kernels, to estimate gains.
#include "workloads.hpp"
using namespace ellipsoid_tree::detail;
template <class F> double ns_per(F&& f, int reps) {
    Timer t; double acc = 0; for (int r = 0; r < reps; ++r) acc += f(r);
    volatile double sink = acc; (void)sink; return 1e9 * t.s() / reps;
}
template <int D> using V = Eigen::Matrix<double, D, 1>;
template <int D> using M = Eigen::Matrix<double, D, D>;
template <int D> struct EF { V<D> mu; M<D> Q; V<D> lam; };   // fixed ellipsoid
template <int D> struct BoxF { V<D> lo, hi; };

template <int D> V<D> support(const EF<D>& E, const V<D>& u) {
    V<D> v = E.lam.cwiseProduct(E.Q.transpose() * u);
    double nn = std::sqrt(std::max(u.dot(E.Q * v), 0.0));
    return nn > 0 ? V<D>(E.mu + E.Q * v / nn) : E.mu;
}
template <int D> bool point_in(const V<D>& x, const EF<D>& E) {
    V<D> z = E.Q.transpose() * (x - E.mu);
    return z.cwiseAbs2().cwiseQuotient(E.lam).sum() <= 1.0;
}
template <int D> bool ellell(const EF<D>& A, const EF<D>& B) {
    V<D> wa = (A.Q.cwiseAbs2() * A.lam).cwiseSqrt(), wb = (B.Q.cwiseAbs2() * B.lam).cwiseSqrt();
    if (((A.mu - wa).array() > (B.mu + wb).array()).any() || ((B.mu - wb).array() > (A.mu + wa).array()).any()) return false;
    V<D> u = B.mu - A.mu;
    auto supp = [](const EF<D>& E, const V<D>& u) { return std::sqrt((E.Q.transpose() * u).cwiseAbs2().dot(E.lam)); };
    if (u.squaredNorm() > supp(A, u) + supp(B, u)) return false;
    M<D> S = B.Q * B.lam.cwiseSqrt().cwiseInverse().asDiagonal() * B.Q.transpose();
    M<D> Mm = S * (A.Q * A.lam.asDiagonal() * A.Q.transpose()) * S;
    Mm = 0.5 * (Mm + Mm.transpose());
    Eigen::SelfAdjointEigenSolver<M<D>> es; es.computeDirect(Mm);
    V<D> l = es.eigenvalues(); V<D> v = es.eigenvectors().transpose() * (S * (A.mu - B.mu));
    auto K = [&](double s) { double acc = 0; for (int i = 0; i < D; ++i) acc += v(i) * v(i) / (1.0 + s * (l(i) - 1.0)); return 1.0 - s * (1 - s) * acc; };
    MinimizeScalarOptions o; o.stop_below = 0.0;
    return minimize_scalar(K, 0.0, 1.0, o).f >= 0.0;
}
// Fixed-size GJK (same Wolfe min-norm scheme as the library).
template <int D> double gjk(const EF<D>& A, const EF<D>& B, double tol, int maxit) {
    constexpr int K = D + 2;
    std::array<V<D>, K> pa, pb, w; std::array<double, K> lam; int m = 1;
    V<D> dir = B.mu - A.mu; if (!(dir.norm() > 0)) dir = V<D>::Unit(0);
    pa[0] = support(A, dir); pb[0] = support(B, V<D>(-dir)); w[0] = pa[0] - pb[0]; lam[0] = 1;
    V<D> v = w[0]; double lower = 0;
    for (int it = 0; it < maxit; ++it) {
        double vn = v.norm(); if (vn <= tol) break;
        V<D> nv = v / vn; V<D> a = support(A, V<D>(-nv)), b = support(B, nv), s = a - b;
        lower = std::max(lower, nv.dot(s)); if (vn - lower <= tol) break;
        bool dup = false; for (int i = 0; i < m; ++i) dup |= (w[i] == s); if (dup) break;
        auto pa2 = pa, pb2 = pb, w2 = w; auto lam2 = lam; int m2 = m;
        pa2[m2] = a; pb2[m2] = b; w2[m2] = s; lam2[m2] = 0; ++m2;
        for (int minor = 0; minor < 2 * (D + 3); ++minor) {
            Eigen::Matrix<double, D + 2, 1> alpha; alpha(0) = 1;
            if (m2 > 1) {
                Eigen::Matrix<double, D, Eigen::Dynamic, 0, D, D + 1> Dm(D, m2 - 1);
                for (int i = 1; i < m2; ++i) Dm.col(i - 1) = w2[i] - w2[0];
                Eigen::Matrix<double, Eigen::Dynamic, 1, 0, D + 1, 1> beta = Dm.completeOrthogonalDecomposition().solve(-w2[0]);
                alpha(0) = 1 - beta.sum(); for (int i = 1; i < m2; ++i) alpha(i) = beta(i - 1);
            }
            bool pos = true; for (int i = 0; i < m2; ++i) pos &= alpha(i) > 0;
            if (pos) { for (int i = 0; i < m2; ++i) lam2[i] = alpha(i); break; }
            double theta = 1; int drop = -1;
            for (int i = 0; i < m2; ++i) if (alpha(i) <= 0) { double den = lam2[i] - alpha(i), th = den > 0 ? lam2[i] / den : 0; if (drop < 0 || th < theta) { theta = th; drop = i; } }
            for (int i = 0; i < m2; ++i) lam2[i] += theta * (alpha(i) - lam2[i]);
            lam2[drop] = 0; int j = 0; double sum = 0;
            for (int i = 0; i < m2; ++i) if (lam2[i] > 0) { pa2[j] = pa2[i]; pb2[j] = pb2[i]; w2[j] = w2[i]; lam2[j] = lam2[i]; sum += lam2[j]; ++j; }
            m2 = j; for (int i = 0; i < m2; ++i) lam2[i] /= sum;
        }
        V<D> v2 = V<D>::Zero(); for (int i = 0; i < m2; ++i) v2 += lam2[i] * w2[i];
        if (!(v2.norm() < vn)) break;
        pa = pa2; pb = pb2; w = w2; lam = lam2; m = m2; v = v2;
    }
    V<D> x = V<D>::Zero(), y = V<D>::Zero(); for (int i = 0; i < m; ++i) { x += lam[i] * pa[i]; y += lam[i] * pb[i]; }
    return (x - y).norm();
}

template <int D> void run() {
    const int n = 4096, reps = 400000;
    auto E = random_ellipsoids(D, n, 3, 2.0);
    std::vector<EllipsoidEigen> EE; std::vector<EF<D>> EFs;
    for (auto& e : E) { EE.push_back(ellipsoid_eigen(e)); EFs.push_back(EF<D>{EE.back().mu, EE.back().Q, EE.back().lambda}); }
    Eigen::MatrixXd X = uniform_points(D, n, 6);
    std::vector<V<D>> XF; for (int i = 0; i < n; ++i) XF.push_back(X.col(i));
    std::vector<AABB> boxes; for (auto& e : E) boxes.push_back(bounding_box(e));
    Eigen::Matrix<double, D, Eigen::Dynamic> lo(D, n), hi(D, n); for (int i = 0; i < n; ++i) { lo.col(i) = boxes[i].lo; hi.col(i) = boxes[i].hi; }
    std::vector<std::pair<int,int>> near;
    for (int i = 0; i < n && near.size() < 4096; ++i) for (int j = i + 1; j < n && near.size() < 4096; ++j)
        if ((E[i].mu - E[j].mu).norm() < 3 * spacing(n, D)) near.push_back({i, j});
    auto er = [&](int i) { return EE[i % n].ref(); };
    std::printf("D=%d                       dynamic   fixed\n", D);
    std::printf("box overlap            %8.1f %8.1f ns\n",
        ns_per([&](int r) { auto& a = boxes[r % n]; auto& b = boxes[r * 7 % n]; return boxes_overlap(a.lo, a.hi, b.lo, b.hi); }, reps),
        ns_per([&](int r) { int a = r % n, b = r * 7 % n; return ((lo.col(a).array() <= hi.col(b).array()).all() && (lo.col(b).array() <= hi.col(a).array()).all()); }, reps));
    std::printf("point-ellipsoid        %8.1f %8.1f ns\n",
        ns_per([&](int r) { return kernel(PointRef{X.col(r % n)}, er(r * 7)); }, reps),
        ns_per([&](int r) { return point_in<D>(XF[r % n], EFs[r * 7 % n]); }, reps));
    std::printf("ell-ell kernel (near)  %8.1f %8.1f ns\n",
        ns_per([&](int r) { auto p = near[r % near.size()]; return kernel(er(p.first), er(p.second)); }, reps / 4),
        ns_per([&](int r) { auto p = near[r % near.size()]; return ellell<D>(EFs[p.first], EFs[p.second]); }, reps / 4));
    int agree = 0; for (auto p : near) agree += kernel(er(p.first), er(p.second)) == ellell<D>(EFs[p.first], EFs[p.second]);
    DistanceOptions raw; raw.polish = false;
    std::printf("ell-ell GJK (nopolish) %8.1f %8.1f ns\n",
        ns_per([&](int r) { auto p = near[r % near.size()]; auto A = er(p.first), B = er(p.second + 3); double sc = std::max(ref_scale(A), ref_scale(B)); return gjk_closest(A, B, 1e-12 * sc, 200).upper; }, reps / 40),
        ns_per([&](int r) { auto p = near[r % near.size()]; auto& A = EFs[p.first]; auto& B = EFs[(p.second + 3) % n]; double sc = std::max(ref_scale(er(p.first)), ref_scale(er(p.second + 3))); return gjk<D>(A, B, 1e-12 * sc, 200); }, reps / 40));
    double maxdiff = 0;
    for (auto p : near) { auto A = er(p.first), B = er(p.second + 3); double sc = std::max(ref_scale(A), ref_scale(B));
        maxdiff = std::max(maxdiff, std::abs(gjk_closest(A, B, 1e-12 * sc, 200).upper - gjk<D>(EFs[p.first], EFs[(p.second + 3) % n], 1e-12 * sc, 200))); }
    std::printf("  (kernel agreement %d/%zu, gjk max diff %.2e)\n", agree, near.size(), maxdiff);
}
int main() { run<2>(); run<3>(); }
