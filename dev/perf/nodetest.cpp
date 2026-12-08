#include "workloads.hpp"
using namespace ellipsoid_tree::detail;
// For ellipsoid-node trees: how much pruning does the exact node test add over cheap screens?
template <class Tree> void run(const char* name, const Tree& T, const std::vector<Ellipsoid>& Q) {
    long internal = 0, box_pass = 0, cheap_prune = 0, exact_prune = 0;
    for (auto& q : Q) {
        PreparedQuery<Ellipsoid> pq(q, T.options().relative_padding);
        pq.with_ref([&](const auto& qr) {
            T.bvh().visit([&](int b) {
                if (!boxes_overlap(pq.lo, pq.hi, T.bvh().node_lo(b), T.bvh().node_hi(b))) return false;
                if (T.bvh().is_leaf(b)) return true;
                ++box_pass;
                return T.bvh().with_node_volume(b, [&](const auto& nr) {
                    // cheap screen: separating plane normal to the center line (support functions only)
                    Eigen::VectorXd u = nr.mu - qr.mu;
                    bool cheap_sep = u.squaredNorm() > ellipsoid_support(qr, u) + ellipsoid_support(nr, u);
                    bool hit = kernel(qr, nr);
                    cheap_prune += cheap_sep; exact_prune += !hit;
                    return hit; }); },
              [&](int) { return true; });
            return 0; });
    }
    std::printf("%-12s internal node tests past AABB/q %.1f: pruned by center-line screen %.1f, by exact test %.1f\n", name, box_pass / double(Q.size()), cheap_prune / double(Q.size()), exact_prune / double(Q.size()));
}
int main() {
    for (int d : {2, 3}) { int N = 100000; auto E = random_ellipsoids(d, N, 1); auto Q = random_ellipsoids(d, 3000, 9, std::pow(3000.0 / N, 1.0 / d));
      std::printf("d=%d\n", d); run("Ellipsoid", EllipsoidTree<Ellipsoid>(E), Q); }
}
