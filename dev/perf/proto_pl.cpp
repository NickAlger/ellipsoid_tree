// Prototype: point location on the library's own tree, re-laid-out in fixed-size arrays.
#include "workloads.hpp"
#include <functional>
using namespace ellipsoid_tree::detail;
template <int D> struct Box { Eigen::Matrix<double, D, 1> lo, hi; };
template <int D> struct Aff { Eigen::Matrix<double, D + 1, D> A; Eigen::Matrix<double, D + 1, 1> b; };
template <int D> struct Proto {
    std::vector<Box<D>> box; std::vector<int> left, ext; // left child index (or -1 for leaf)
    std::vector<Aff<D>> aff;                             // by external index
    template <class Tree> Proto(const Tree& T, bool preorder) {
        const auto& H = T.bvh(); int nn = H.num_nodes();
        std::vector<int> order; // new position of each heap node
        order.reserve(nn);
        if (preorder) { std::vector<int> st{0}; while (!st.empty()) { int b = st.back(); st.pop_back(); order.push_back(b); if (!H.is_leaf(b)) { st.push_back(2*b+2); st.push_back(2*b+1); } } }
        else for (int b = 0; b < nn; ++b) order.push_back(b);
        std::vector<int> pos(nn); for (int i = 0; i < nn; ++i) pos[order[i]] = i;
        box.resize(nn); left.resize(nn); ext.resize(nn);
        for (int i = 0; i < nn; ++i) { int b = order[i]; box[i].lo = H.node_lo(b); box[i].hi = H.node_hi(b);
            left[i] = H.is_leaf(b) ? -1 : pos[2*b+1]; ext[i] = H.is_leaf(b) ? H.external_index(b) : -1; }
        // right child is stored as pos[2b+2]; for preorder it's after left subtree; store in ext for internal nodes
        for (int i = 0; i < nn; ++i) { int b = order[i]; if (!H.is_leaf(b)) ext[i] = pos[2*b+2]; }
        aff.resize(T.size());
        for (int e = 0; e < T.size(); ++e) { auto Ab = simplex_transform(T.object(e).V); aff[e].A = Ab.first; aff[e].b = Ab.second; }
    }
    int locate(const Eigen::Matrix<double, D, 1>& x) const {
        int st[128]; int sp = 0; st[sp++] = 0;
        while (sp) { int i = st[--sp]; const Box<D>& B = box[i];
            if ((x.array() < B.lo.array()).any() || (x.array() > B.hi.array()).any()) continue;
            if (left[i] < 0) { int e = ext[i]; if (((aff[e].A * x + aff[e].b).array() >= 0.0).all()) return e; }
            else { st[sp++] = ext[i]; st[sp++] = left[i]; } }
        return -1;
    }
};
template <int D> struct Bucketed {
    std::vector<Box<D>> box; std::vector<int> a, b; // internal: a=left, b=right ; leaf: a=-1-start, b=stop (positions in obj arrays)
    std::vector<Box<D>> obox; std::vector<Aff<D>> aff; std::vector<int> oext;
    template <class Tree> Bucketed(const Tree& T, int B) {
        const auto& H = T.bvh();
        const auto& perm = H.permutation();
        obox.resize(T.size()); aff.resize(T.size()); oext.resize(T.size());
        for (int k = 0; k < T.size(); ++k) { int e = perm[k]; oext[k] = e; auto bb = bounding_box(T.object(e)); obox[k].lo = bb.lo; obox[k].hi = bb.hi;
            auto Ab = simplex_transform(T.object(e).V); aff[k].A = Ab.first; aff[k].b = Ab.second; }
        // preorder emit
        std::function<int(int)> emit = [&](int h) -> int {
            int i = box.size(); box.push_back({H.node_lo(h), H.node_hi(h)}); a.push_back(0); this->b.push_back(0);
            auto r = H.leaf_range(h);
            if (r.second - r.first <= B) { a[i] = -1 - r.first; this->b[i] = r.second; }
            else { int l = emit(2*h+1); int rr = emit(2*h+2); a[i] = l; this->b[i] = rr; }
            return i; };
        emit(0);
    }
    int locate(const Eigen::Matrix<double, D, 1>& x) const {
        int st[128]; int sp = 0; st[sp++] = 0;
        while (sp) { int i = st[--sp]; const Box<D>& Bx = box[i];
            if ((x.array() < Bx.lo.array()).any() || (x.array() > Bx.hi.array()).any()) continue;
            if (a[i] < 0) { for (int k = -1 - a[i]; k < b[i]; ++k) {
                    if ((x.array() < obox[k].lo.array()).any() || (x.array() > obox[k].hi.array()).any()) continue;
                    if (((aff[k].A * x + aff[k].b).array() >= 0.0).all()) return oext[k]; } }
            else { st[sp++] = b[i]; st[sp++] = a[i]; } }
        return -1;
    }
};
template <int D> void run(int N) {
    auto S = kuhn_mesh(D, N, 1); AABBTree<Simplex> T(S);
    int M = 300000; Eigen::MatrixXd X = uniform_points(D, M, 7);
    std::vector<Eigen::Matrix<double, D, 1>> XF(M); for (int i = 0; i < M; ++i) XF[i] = X.col(i);
    Timer t0; long s0 = 0; for (int i = 0; i < M; ++i) s0 += T.first_collision(Eigen::VectorXd(X.col(i))); double a = t0.s();
    Proto<D> P(T, false), Q(T, true);
    Timer t1; long s1 = 0; for (int i = 0; i < M; ++i) s1 += P.locate(XF[i]); double b = t1.s();
    Timer t2; long s2 = 0; for (int i = 0; i < M; ++i) s2 += Q.locate(XF[i]); double c = t2.s();
    std::vector<int> p = geometric_sort(X);
    Timer t3; long s3 = 0; for (int i = 0; i < M; ++i) s3 += Q.locate(XF[p[i]]); double e = t3.s();
    double tb[3]; int Bs[3] = {4, 8, 16}; long sb = 0;
    for (int j = 0; j < 3; ++j) { Bucketed<D> BK(T, Bs[j]); Timer tt; long ss = 0; for (int i = 0; i < M; ++i) ss += BK.locate(XF[i]); tb[j] = tt.s(); sb += (ss != s0); }
    std::printf("   buckets(preorder, unsorted queries): B=4 %.3f  B=8 %.3f  B=16 %.3f us/q (mismatches %ld)\n", 1e6*tb[0]/M, 1e6*tb[1]/M, 1e6*tb[2]/M, sb);
    std::printf("d=%d N=%zu first_collision: library %.3f us/q | fixed-size heap layout %.3f | fixed-size preorder %.3f | + sorted queries %.3f  (same answers: %d)\n",
        D, S.size(), 1e6*a/M, 1e6*b/M, 1e6*c/M, 1e6*e/M, int(s0 == s1 && s1 == s2 && s2 == s3));
}
int main() { for (int N : {100000, 1000000}) { run<2>(N); run<3>(N); } }
