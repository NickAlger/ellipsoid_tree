// Point 4: how much of the fixed-dimension gain survives if data is in flat
// contiguous arrays and the dimension stays a runtime value?
#include "workloads.hpp"
#include <functional>
using namespace ellipsoid_tree::detail;
template <class F> double ns_per(F&& f, int reps) { Timer t; double acc = 0; for (int r = 0; r < reps; ++r) acc += f(r); volatile double s = acc; (void)s; return 1e9 * t.s() / reps; }
template <int D> using V = Eigen::Matrix<double, D, 1>;

struct Flat {             // structure-of-arrays storage, runtime d
    int d, n; std::vector<double> lo, hi, mu, Q, lam;
};
// ---- kernels, runtime d, raw loops over flat arrays (no Eigen temporaries)
inline bool box_rt(const double* alo, const double* ahi, const double* blo, const double* bhi, int d) {
    for (int k = 0; k < d; ++k) if (alo[k] > bhi[k] || blo[k] > ahi[k]) return false; return true; }
inline bool pie_rt(const double* x, const double* mu, const double* Q, const double* lam, int d) {
    double s = 0; for (int k = 0; k < d; ++k) { double z = 0; for (int i = 0; i < d; ++i) z += Q[k * d + i] * (x[i] - mu[i]); s += z * z / lam[k]; } return s <= 1.0; }
// ---- same, Eigen Map with runtime size (naive expression: may allocate)
inline bool pie_map(const double* x, const double* mu, const double* Q, const double* lam, int d) {
    Eigen::Map<const Eigen::VectorXd> X(x, d), M(mu, d), L(lam, d); Eigen::Map<const Eigen::MatrixXd> QQ(Q, d, d);
    return (QQ.transpose() * (X - M)).cwiseAbs2().cwiseQuotient(L).sum() <= 1.0; }
// ---- Eigen with inline capacity (MaxRows = 4): runtime d, no heap
using VS = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 4, 1>;
inline bool pie_inline(const double* x, const double* mu, const double* Q, const double* lam, int d) {
    Eigen::Map<const Eigen::VectorXd> X(x, d), M(mu, d), L(lam, d); Eigen::Map<const Eigen::MatrixXd> QQ(Q, d, d);
    VS z = QQ.transpose() * (X - M); return z.cwiseAbs2().cwiseQuotient(L).sum() <= 1.0; }
// ---- fixed D
template <int D> bool pie_fix(const double* x, const double* mu, const double* Q, const double* lam) {
    Eigen::Map<const V<D>> X(x), M(mu), L(lam); Eigen::Map<const Eigen::Matrix<double, D, D>> QQ(Q);
    return (QQ.transpose() * (X - M)).cwiseAbs2().cwiseQuotient(L).sum() <= 1.0; }
template <int D> bool box_fix(const double* alo, const double* ahi, const double* blo, const double* bhi) {
    Eigen::Map<const V<D>> a(alo), A(ahi), b(blo), B(bhi); return (a.array() <= B.array()).all() && (b.array() <= A.array()).all(); }

// ---- small symmetric eigensolve: dynamic (fresh), dynamic (reused workspace), inline, fixed direct
template <int D> void eig(int d, const std::vector<Eigen::MatrixXd>& S) {
    int n = S.size();
    std::vector<Eigen::Matrix<double, D, D>> SF(n); for (int i = 0; i < n; ++i) SF[i] = S[i];
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> reuse(d);
    using MS = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 4, 4>;
    std::printf("  eigensolve %dx%d: dynamic fresh %.0f | dynamic reused workspace %.0f | inline capacity %.0f | fixed iterative %.0f | fixed computeDirect %.0f ns\n", d, d,
        ns_per([&](int r) { Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S[r % n]); return es.eigenvalues()(0); }, 200000),
        ns_per([&](int r) { reuse.compute(S[r % n]); return reuse.eigenvalues()(0); }, 200000),
        ns_per([&](int r) { Eigen::SelfAdjointEigenSolver<MS> es{MS(S[r % n])}; return es.eigenvalues()(0); }, 200000),
        ns_per([&](int r) { Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, D, D>> es(SF[r % n]); return es.eigenvalues()(0); }, 200000),
        ns_per([&](int r) { Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, D, D>> es; es.computeDirect(SF[r % n]); return es.eigenvalues()(0); }, 200000));
}

// ---- point location traversal on the library's tree, preorder layout
struct PL {
    int d; std::vector<double> lo, hi, A, b; std::vector<int> left, right, ext;
    template <class Tree> PL(const Tree& T) : d(T.dim()) {
        const auto& H = T.bvh(); int nn = H.num_nodes(); std::vector<int> order, pos(nn), st{0};
        while (!st.empty()) { int b = st.back(); st.pop_back(); order.push_back(b); if (!H.is_leaf(b)) { st.push_back(2*b+2); st.push_back(2*b+1); } }
        for (int i = 0; i < nn; ++i) pos[order[i]] = i;
        lo.resize(nn * d); hi.resize(nn * d); left.resize(nn); right.resize(nn); ext.resize(nn);
        for (int i = 0; i < nn; ++i) { int b = order[i]; for (int k = 0; k < d; ++k) { lo[i*d+k] = H.node_lo(b)(k); hi[i*d+k] = H.node_hi(b)(k); }
            left[i] = H.is_leaf(b) ? -1 : pos[2*b+1]; right[i] = H.is_leaf(b) ? -1 : pos[2*b+2]; ext[i] = H.is_leaf(b) ? H.external_index(b) : -1; }
        A.resize(size_t(T.size()) * (d + 1) * d); b.resize(size_t(T.size()) * (d + 1));
        for (int e = 0; e < T.size(); ++e) { auto Ab = simplex_transform(T.object(e).V);
            for (int r = 0; r <= d; ++r) { b[e*(d+1)+r] = Ab.second(r); for (int k = 0; k < d; ++k) A[(size_t(e)*(d+1)+r)*d+k] = Ab.first(r, k); } }
    }
    int locate_rt(const double* x) const {   // runtime d
        int st[128], sp = 0; st[sp++] = 0;
        while (sp) { int i = st[--sp]; const double* l = &lo[i*d]; const double* h = &hi[i*d]; bool out = false;
            for (int k = 0; k < d; ++k) out |= (x[k] < l[k]) | (x[k] > h[k]); if (out) continue;
            if (left[i] < 0) { int e = ext[i]; bool in = true; const double* Ae = &A[size_t(e)*(d+1)*d];
                for (int r = 0; r <= d && in; ++r) { double v = b[e*(d+1)+r]; for (int k = 0; k < d; ++k) v += Ae[r*d+k] * x[k]; in = v >= 0; }
                if (in) return e; }
            else { st[sp++] = right[i]; st[sp++] = left[i]; } }
        return -1; }
    template <int D> int locate_fix(const double* x) const {
        int st[128], sp = 0; st[sp++] = 0;
        while (sp) { int i = st[--sp]; const double* l = &lo[i*D]; const double* h = &hi[i*D]; bool out = false;
            for (int k = 0; k < D; ++k) out |= (x[k] < l[k]) | (x[k] > h[k]); if (out) continue;
            if (left[i] < 0) { int e = ext[i]; bool in = true; const double* Ae = &A[size_t(e)*(D+1)*D];
                for (int r = 0; r <= D && in; ++r) { double v = b[e*(D+1)+r]; for (int k = 0; k < D; ++k) v += Ae[r*D+k] * x[k]; in = v >= 0; }
                if (in) return e; }
            else { st[sp++] = right[i]; st[sp++] = left[i]; } }
        return -1; }
};

template <int D> void run() {
    const int n = 4096, reps = 1000000, d = D;
    auto E = random_ellipsoids(d, n, 3, 2.0); Eigen::MatrixXd X = uniform_points(d, n, 6);
    Flat F{d, n}; F.lo.resize(n*d); F.hi.resize(n*d); F.mu.resize(n*d); F.Q.resize(n*d*d); F.lam.resize(n*d);
    std::vector<EllipsoidEigen> EE; std::vector<AABB> boxes;
    for (int i = 0; i < n; ++i) { EE.push_back(ellipsoid_eigen(E[i])); boxes.push_back(bounding_box(E[i]));
        for (int k = 0; k < d; ++k) { F.lo[i*d+k] = boxes[i].lo(k); F.hi[i*d+k] = boxes[i].hi(k); F.mu[i*d+k] = EE[i].mu(k); F.lam[i*d+k] = EE[i].lambda(k);
            for (int j = 0; j < d; ++j) F.Q[(i*d+k)*d+j] = EE[i].Q(j, k); } }   // row k of Q^T = column k of Q
    std::vector<double> XF(X.data(), X.data() + n * d);
    std::printf("d=%d\n", d);
    std::printf("  box overlap:        library %.1f | flat runtime-d loop %.1f | flat fixed-D %.1f ns\n",
        ns_per([&](int r) { auto& a = boxes[r % n]; auto& b = boxes[r * 7 % n]; return boxes_overlap(a.lo, a.hi, b.lo, b.hi); }, reps),
        ns_per([&](int r) { int a = r % n, b = r * 7 % n; return box_rt(&F.lo[a*d], &F.hi[a*d], &F.lo[b*d], &F.hi[b*d], d); }, reps),
        ns_per([&](int r) { int a = r % n, b = r * 7 % n; return box_fix<D>(&F.lo[a*D], &F.hi[a*D], &F.lo[b*D], &F.hi[b*D]); }, reps));
    // Q stored so that Q[k*d+i] = Q(i,k): pie_rt uses row-major access of Q^T; the Eigen maps read column-major Q^T? check agreement
    int agree = 0; for (int r = 0; r < n; ++r) { int e = r * 7 % n; bool ref = kernel(PointRef{X.col(r)}, EE[e].ref());
        agree += (ref == pie_rt(&XF[r*d], &F.mu[e*d], &F.Q[e*d*d], &F.lam[e*d], d)); }
    // For the Eigen variants, column-major Map of the Q block reads M(i,k) = Q[k*d+i] = Q(i,k): that is Q itself.
    std::printf("  point in ellipsoid: library %.1f | flat runtime-d loop %.1f | flat Eigen Map (temporaries) %.1f | flat inline-capacity %.1f | flat fixed-D %.1f ns   (agree %d/%d)\n",
        ns_per([&](int r) { return kernel(PointRef{X.col(r % n)}, EE[r * 7 % n].ref()); }, reps),
        ns_per([&](int r) { int e = r * 7 % n; return pie_rt(&XF[(r % n)*d], &F.mu[e*d], &F.Q[e*d*d], &F.lam[e*d], d); }, reps),
        ns_per([&](int r) { int e = r * 7 % n; return pie_map(&XF[(r % n)*d], &F.mu[e*d], &F.Q[e*d*d], &F.lam[e*d], d); }, reps),
        ns_per([&](int r) { int e = r * 7 % n; return pie_inline(&XF[(r % n)*d], &F.mu[e*d], &F.Q[e*d*d], &F.lam[e*d], d); }, reps),
        ns_per([&](int r) { int e = r * 7 % n; return pie_fix<D>(&XF[(r % n)*D], &F.mu[e*D], &F.Q[e*D*D], &F.lam[e*D]); }, reps), agree, n);
    std::vector<Eigen::MatrixXd> S; for (auto& e : E) S.push_back(e.Sigma); eig<D>(d, S);
    for (int N : {100000, 1000000}) {
        auto M = kuhn_mesh(d, N, 1); AABBTree<Simplex> T(M); PL P(T);
        int Mq = 300000; Eigen::MatrixXd Y = uniform_points(d, Mq, 7);
        Timer t0; long s0 = 0; for (int i = 0; i < Mq; ++i) s0 += T.first_collision(Eigen::VectorXd(Y.col(i))); double a = t0.s();
        Timer t1; long s1 = 0; for (int i = 0; i < Mq; ++i) s1 += P.locate_rt(Y.col(i).data()); double b = t1.s();
        Timer t2; long s2 = 0; for (int i = 0; i < Mq; ++i) s2 += P.template locate_fix<D>(Y.col(i).data()); double c = t2.s();
        std::printf("  point location, %zu cells: library %.3f | flat runtime-d %.3f | flat fixed-D %.3f us/q (same answers %d)\n", M.size(), 1e6*a/Mq, 1e6*b/Mq, 1e6*c/Mq, int(s0 == s1 && s1 == s2));
    }
}
int main() { run<2>(); run<3>(); }
