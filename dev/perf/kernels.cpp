#include "workloads.hpp"
using namespace ellipsoid_tree::detail;
template <class F> double ns_per(F&& f, int reps) {
    Timer t; double acc = 0; for (int r = 0; r < reps; ++r) acc += f(r);
    volatile double sink = acc; (void)sink; return 1e9 * t.s() / reps;
}
int main(int argc, char** argv) {
    int d = std::atoi(argv[1]);
    const int n = 4096, reps = 400000;
    auto E = random_ellipsoids(d, n, 3, 2.0);
    auto B = random_balls(d, n, 4, 2.0);
    auto S = kuhn_mesh(d, n, 5);
    Eigen::MatrixXd X = uniform_points(d, n, 6);
    std::vector<EllipsoidEigen> EE; for (auto& e : E) EE.push_back(ellipsoid_eigen(e));
    std::vector<std::pair<Eigen::MatrixXd, Eigen::VectorXd>> Ab; for (auto& s : S) Ab.push_back(simplex_transform(s.V));
    std::vector<AABB> boxes; for (auto& e : E) boxes.push_back(bounding_box(e));
    int ns = S.size();
    auto er = [&](int i) { return EE[i % n].ref(); };
    auto sr = [&](int i) { int k = i % ns; return SimplexRef{S[k].V, &Ab[k].first, &Ab[k].second}; };
    auto pr = [&](int i) { return PointRef{X.col(i % n)}; };
    auto br = [&](int i) { return BallRef{B[i % n].center, B[i % n].radius}; };
    auto ar = [&](int i) { return AABBRef{boxes[i % n].lo, boxes[i % n].hi}; };
    std::printf("d=%d\n", d);
    std::printf("kernel point-ellipsoid      %8.1f ns\n", ns_per([&](int r) { return kernel(pr(r), er(r * 7)); }, reps));
    std::printf("kernel point-simplex        %8.1f ns\n", ns_per([&](int r) { return kernel(pr(r), sr(r * 7)); }, reps));
    std::printf("kernel point-box            %8.1f ns\n", ns_per([&](int r) { return kernel(pr(r), ar(r * 7)); }, reps));
    std::printf("kernel ball-ellipsoid       %8.1f ns\n", ns_per([&](int r) { return kernel(br(r), er(r * 7)); }, reps));
    std::printf("kernel box-ellipsoid        %8.1f ns\n", ns_per([&](int r) { return kernel(ar(r), er(r * 7)); }, reps / 4));
    std::printf("kernel ell-ell (random)     %8.1f ns\n", ns_per([&](int r) { return kernel(er(r), er(r * 7 + 1)); }, reps));
    // overlapping-ish pairs: neighbours in a near list
    std::vector<std::pair<int,int>> near;
    for (int i = 0; i < n && near.size() < 4096; ++i) for (int j = i + 1; j < n && near.size() < 4096; ++j)
        if ((E[i].mu - E[j].mu).norm() < 1.5 * spacing(n, d) * 2.0) near.push_back({i, j});
    std::printf("  near pairs=%zu\n", near.size());
    std::printf("kernel ell-ell (near)       %8.1f ns\n", ns_per([&](int r) { auto p = near[r % near.size()]; return kernel(er(p.first), er(p.second)); }, reps / 4));
    std::printf("kernel ell-simplex (near)   %8.1f ns\n", ns_per([&](int r) { auto p = near[r % near.size()]; return kernel(er(p.first), sr(p.second)); }, reps / 4));
    std::printf("kernel box-box              %8.1f ns\n", ns_per([&](int r) { return kernel(ar(r), ar(r * 7)); }, reps));
    std::printf("boxes_overlap(node test)    %8.1f ns\n", ns_per([&](int r) { auto a = ar(r), b = ar(r * 7); return boxes_overlap(a.lo, a.hi, b.lo, b.hi); }, reps));
    DistanceOptions o, raw; raw.polish = false;
    std::printf("closest point-ellipsoid     %8.1f ns\n", ns_per([&](int r) { return closest(pr(r), er(r * 7), raw).distance; }, reps / 4));
    std::printf("closest point-simplex       %8.1f ns\n", ns_per([&](int r) { return closest(pr(r), sr(r * 7), raw).distance; }, reps / 4));
    std::printf("closest point-point         %8.1f ns\n", ns_per([&](int r) { return closest(pr(r), pr(r * 7), raw).distance; }, reps));
    std::printf("closest ell-ell GJK nopol   %8.1f ns\n", ns_per([&](int r) { auto p = near[r % near.size()]; return closest(er(p.first), er(p.second + 3), raw).distance; }, reps / 40));
    std::printf("closest ell-ell GJK polish  %8.1f ns\n", ns_per([&](int r) { auto p = near[r % near.size()]; return closest(er(p.first), er(p.second + 3), o).distance; }, reps / 40));
    std::printf("closest ell-simplex nopol   %8.1f ns\n", ns_per([&](int r) { auto p = near[r % near.size()]; return closest(er(p.first), sr(p.second + 3), raw).distance; }, reps / 40));
    std::printf("closest simplex-simplex     %8.1f ns\n", ns_per([&](int r) { return closest(sr(r), sr(r * 7 + 5), raw).distance; }, reps / 40));
    std::printf("farthest point-ball         %8.1f ns\n", ns_per([&](int r) { return farthest(pr(r), br(r * 7), raw).distance; }, reps / 4));
    std::printf("ellipsoid_eigen (no precomp)%8.1f ns\n", ns_per([&](int r) { return ellipsoid_eigen(E[r % n]).lambda(0); }, reps / 4));
}
