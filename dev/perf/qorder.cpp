#include "workloads.hpp"
int main() {
    for (int d : {2, 3}) for (int N : {100000, 1000000}) {
        auto S = kuhn_mesh(d, N, 1); AABBTree<Simplex> T(S);
        int M = 400000; Eigen::MatrixXd X = uniform_points(d, M, 7);
        std::vector<int> p = geometric_sort(X); Eigen::MatrixXd Xs(d, M); for (int i = 0; i < M; ++i) Xs.col(i) = X.col(p[i]);
        Timer t1; auto r1 = T.point_collisions_batch(X, 1); double a = t1.s();
        Timer t2; auto r2 = T.point_collisions_batch(Xs, 1); double b = t2.s();
        Timer t3; auto p2 = geometric_sort(X); double c = t3.s();
        std::printf("d=%d N=%d point location: random order %.3f us/q, sorted order %.3f us/q (sort cost %.3f us/q)\n", d, (int)S.size(), 1e6*a/M, 1e6*b/M, 1e6*c/M);
    }
}
