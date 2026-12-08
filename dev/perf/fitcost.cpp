#include "workloads.hpp"
using namespace ellipsoid_tree::detail;
template <class F> double ns_per(F&& f, int reps) { Timer t; double acc = 0; for (int r = 0; r < reps; ++r) acc += f(r); volatile double s = acc; (void)s; return 1e9 * t.s() / reps; }
int main() {
  for (int d : {2, 3}) {
    int n = 4096; auto E = random_ellipsoids(d, n, 3, 2.0);
    std::vector<EllipsoidEigen> EE; for (auto& e : E) EE.push_back(ellipsoid_eigen(e));
    Eigen::VectorXd c = Eigen::VectorXd::Constant(d, 0.5);
    std::printf("d=%d farthest_squared exact %.1f ns, cheap %.1f ns, farthest_point %.1f ns\n", d,
      ns_per([&](int r) { return farthest_squared(EE[r % n].ref(), c); }, 200000),
      ns_per([&](int r) { return farthest_squared_cheap(EE[r % n].ref(), c); }, 200000),
      ns_per([&](int r) { return farthest_point(EE[r % n].ref(), c).value; }, 200000));
    // tree farthest query vs brute force: B&B over an already-built tree
    for (int N : {10000, 100000}) {
      auto L = random_ellipsoids(d, N, 1);
      AABBTree<Ellipsoid> T(L);
      Eigen::MatrixXd X = uniform_points(d, 200, 5);
      DistanceOptions raw; raw.polish = false;
      Timer t1; for (int i = 0; i < 200; ++i) T.farthest(Eigen::VectorXd(X.col(i)), raw); double tt = t1.s() / 200;
      Timer t2; double best = 0; for (int i = 0; i < 20; ++i) { for (int k = 0; k < N; ++k) T.with_leaf_ref(k, [&](const auto& r){ best = std::max(best, farthest_squared(r, X.col(i))); return 0; }); } double tb = t2.s() / 20;
      std::printf("   N=%d farthest-from-point: tree B&B %.1f us vs exact brute force %.1f us (%.0fx)\n", N, 1e6 * tt, 1e6 * tb, tb / tt);
    }
  }
}
