#include "workloads.hpp"
using namespace ellipsoid_tree::detail;
int main(int argc, char** argv) {
    int d = std::atoi(argv[1]); int n = 2000;
    auto E = random_ellipsoids(d, n, 3, 2.0);
    std::vector<EllipsoidEigen> EE; for (auto& e : E) EE.push_back(ellipsoid_eigen(e));
    for (double tol : {1e-12, 1e-9, 1e-6, 1e-3}) {
        std::vector<int> its; 
        for (int i = 0; i < 400; ++i) {
            auto A = EE[i].ref(), B = EE[(i * 7 + 13) % n].ref();
            if (kernel(A, B)) continue;
            double scale = std::max(ref_scale(A), ref_scale(B));
            int it;
            for (it = 1; it < 400; ++it) { GJKResult g = gjk_closest(A, B, tol * scale, it); if (g.upper - g.lower <= tol*scale) break; }
            its.push_back(it);
        }
        std::sort(its.begin(), its.end());
        std::printf("d=%d tol=%g gjk iterations: median %d p90 %d max %d (n=%zu)\n", d, tol, its[its.size()/2], its[its.size()*9/10], its.back(), its.size());
    }
}
