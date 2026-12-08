#include "workloads.hpp"
int main(int argc, char** argv) {
    int d = std::atoi(argv[1]), N = std::atoi(argv[2]), th = argc > 3 ? std::atoi(argv[3]) : 1;
    BuildOptions bo; bo.num_threads = th;
    auto run = [&](const char* name, auto tree_tag, auto leaves) {
        using T = decltype(tree_tag);
        for (auto& x : g_phase) x = 0;
        Timer t; T tree(leaves, bo); double tt = t.s();
        std::printf("%-22s d=%d N=%d total=%.3f prepare=%.3f topology=%.3f boxes=%.3f fit=%.3f measure=%.3f copy=%.3f\n", name, d, (int)leaves.size(), tt,
            g_phase[0], g_phase[1], g_phase[2], g_phase[3], g_phase[4], tt - g_phase[0]-g_phase[1]-g_phase[2]-g_phase[3]-g_phase[4]);
    };
    auto E = random_ellipsoids(d, N, 1); auto P = random_point_objs(d, N, 1); auto S = kuhn_mesh(d, N, 1); auto B = random_balls(d, N, 1);
    run("AABB<Point>", AABBTree<Point>(), P);
    run("AABB<Ellipsoid>", AABBTree<Ellipsoid>(), E);
    run("AABB<Simplex>", AABBTree<Simplex>(), S);
    run("Ball<Point>", BallTree<Point>(), P);
    run("Ball<Ball>", BallTree<Ball>(), B);
    run("Ball<Ellipsoid>", BallTree<Ellipsoid>(), E);
    run("Ball<Simplex>", BallTree<Simplex>(), S);
    run("Ellipsoid<Point>", EllipsoidTree<Point>(), P);
    run("Ellipsoid<Ellipsoid>", EllipsoidTree<Ellipsoid>(), E);
    run("Ellipsoid<Simplex>", EllipsoidTree<Simplex>(), S);
}
