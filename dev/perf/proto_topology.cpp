#include "workloads.hpp"
#include <thread>
using namespace ellipsoid_tree::detail;
// Replica of BVH::build_topology (sort) and an nth_element variant; same partition.
template <bool Nth, int D>
std::vector<int> topo(const Eigen::MatrixXd& keysd, int nthreads) {
    const int n = keysd.cols(), nn = 2 * n - 1;
    Eigen::Matrix<double, D, Eigen::Dynamic> keys = keysd;
    std::vector<int> perm(n); std::iota(perm.begin(), perm.end(), 0);
    std::vector<int> start(nn), stop(nn), i2e(nn, -1);
    start[0] = 0; stop[0] = n;
    auto split = [&](int node) {
        const int s0 = start[node], s1 = stop[node];
        Eigen::Matrix<double, D, 1> kmin = keys.col(perm[s0]), kmax = kmin;
        for (int ii = s0 + 1; ii < s1; ++ii) { kmin = kmin.cwiseMin(keys.col(perm[ii])); kmax = kmax.cwiseMax(keys.col(perm[ii])); }
        int axis = 0; (kmax - kmin).maxCoeff(&axis);
        auto cmp = [&](int a, int b) { double ka = keys(axis, a), kb = keys(axis, b); return ka < kb || (ka == kb && a < b); };
        const int mid = s0 + heap_left_size(s1 - s0);
        if (Nth) std::nth_element(perm.begin() + s0, perm.begin() + mid, perm.begin() + s1, cmp);
        else std::sort(perm.begin() + s0, perm.begin() + s1, cmp);
        start[2*node+1] = s0; stop[2*node+1] = mid; start[2*node+2] = mid; stop[2*node+2] = s1;
    };
    // level-synchronous: nodes of one level are independent
    int lvl_begin = 0, lvl_end = 1;
    while (lvl_begin < nn) {
        auto body = [&](std::ptrdiff_t a, std::ptrdiff_t b) { for (auto node = a; node < b; ++node) {
            if (stop[node] - start[node] == 1) i2e[node] = perm[start[node]]; else split(node); } };
        if (nthreads > 1 && lvl_end - lvl_begin >= 2) parallel_for(lvl_begin, lvl_end, body, nthreads, 1);
        else body(lvl_begin, lvl_end);
        lvl_begin = lvl_end; lvl_end = std::min(nn, 2 * lvl_end + 1);
    }
    return i2e;
}
int main() {
    for (int N : {100000, 1000000, 4000000}) {
        Eigen::MatrixXd K = uniform_points(3, N, 1);
        Timer t0; auto a = topo<false, 3>(K, 1); double ts = t0.s();
        Timer t1; auto b = topo<true, 3>(K, 1); double tn = t1.s();
        Timer t2; auto c = topo<true, 3>(K, 2); double tp = t2.s();
        std::printf("N=%d sort %.3fs  nth_element %.3fs  nth+2threads %.3fs  identical=%d\n", N, ts, tn, tp, int(a == b && b == c));
    }
}
