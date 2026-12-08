// Prototype: allocation-free, fixed-size best-first k-NN on the library's own AABB<Point> tree.
#include "workloads.hpp"
#include <queue>
template <int D> struct KNN {
    std::vector<Eigen::Matrix<double, D, 1>> lo, hi; std::vector<int> ext; int nn;
    KNN(const AABBTree<Point>& T) { const auto& H = T.bvh(); nn = H.num_nodes(); lo.resize(nn); hi.resize(nn); ext.resize(nn);
        for (int b = 0; b < nn; ++b) { lo[b] = H.node_lo(b); hi[b] = H.node_hi(b); ext[b] = H.is_leaf(b) ? H.external_index(b) : -1; } }
    double bd(int b, const Eigen::Matrix<double, D, 1>& x) const {
        return ((lo[b] - x).cwiseMax(x - hi[b]).cwiseMax(0.0)).squaredNorm(); }
    void query(const Eigen::Matrix<double, D, 1>& x, int k, std::vector<std::pair<double, int>>& best,
               std::vector<std::pair<double, int>>& heap) const {
        best.clear(); heap.clear(); auto gt = std::greater<std::pair<double, int>>();
        heap.emplace_back(bd(0, x), 0);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), gt); auto [kb, b] = heap.back(); heap.pop_back();
            if ((int)best.size() == k && kb > best.back().first) break;
            if (2 * b + 1 >= nn) { // leaf: exact distance == box distance for a point leaf (padded box aside)
                double dd = kb; std::pair<double, int> item{dd, ext[b]};
                auto pos = std::upper_bound(best.begin(), best.end(), item); best.insert(pos, item); if ((int)best.size() > k) best.pop_back();
            } else for (int c : {2 * b + 1, 2 * b + 2}) { double v = bd(c, x); if ((int)best.size() < k || v <= best.back().first) { heap.emplace_back(v, c); std::push_heap(heap.begin(), heap.end(), gt); } }
        }
    }
};
template <int D> void run(int N) {
    Eigen::MatrixXd P = uniform_points(D, N, 1); AABBTree<Point> T(P);
    int M = 50000, k = 10; Eigen::MatrixXd X = uniform_points(D, M, 7);
    Timer t0; for (int i = 0; i < M; ++i) T.closest_k(Eigen::VectorXd(X.col(i)), k); double a = t0.s();
    KNN<D> K(T); std::vector<std::pair<double, int>> best, heap; Timer t1; long s = 0;
    for (int i = 0; i < M; ++i) { K.query(X.col(i), k, best, heap); s += best[0].second; } double b = t1.s();
    KDTree kd(P); Timer t2; auto r = kd.query(X, k, 1); double c = t2.s();
    std::printf("d=%d N=%d 10-NN: library closest_k %.2f us/q | fixed-size alloc-free best-first on same tree %.2f us/q | KDTree %.2f us/q\n", D, N, 1e6*a/M, 1e6*b/M, 1e6*c/M);
}
int main() { for (int N : {100000, 1000000}) { run<2>(N); run<3>(N); } }
