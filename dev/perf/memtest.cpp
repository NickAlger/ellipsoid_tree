#include "workloads.hpp"
#include <malloc.h>
static size_t heap() { struct mallinfo2 m = mallinfo2(); return m.uordblks + m.hblkhd; } // small + mmapped
template <class T, class Gen> void run(const char* name, Gen gen) {
    size_t before = heap();
    auto leaves = gen(); size_t input = heap() - before;
    T tree(std::move(leaves)); decltype(leaves)().swap(leaves);
    size_t held = heap() - before;
    std::printf("%-26s input objects %4.0f B/obj   tree holds %4.0f B/obj\n", name, double(input) / tree.size(), double(held) / tree.size());
}
int main() {
    run<AABBTree<Ellipsoid>>("AABBTree<Ellipsoid>", []{ return random_ellipsoids(3, 1000000, 1); });
    run<AABBTree<Simplex>>("AABBTree<Simplex>", []{ return kuhn_mesh(3, 1000000, 1); });
    run<AABBTree<Point>>("AABBTree<Point>", []{ return random_point_objs(3, 1000000, 1); });
    run<EllipsoidTree<Ellipsoid>>("EllipsoidTree<Ellipsoid>", []{ return random_ellipsoids(3, 200000, 1); });
}
