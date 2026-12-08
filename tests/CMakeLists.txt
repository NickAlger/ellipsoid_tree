# SPDX-License-Identifier: MIT
add_executable(ellipsoid_tree_tests
    test_main.cpp
    test_parallel_for.cpp
    test_minimize_scalar.cpp
    test_geometry.cpp
    test_intersections_closed_form.cpp
    test_intersections_ellipsoid.cpp
    test_intersections_simplex.cpp
    test_bvh.cpp
    test_box_forest.cpp
    test_object_trees.cpp
    test_object_trees_aabb.cpp
    test_object_trees_ball.cpp
    test_object_trees_ellipsoid.cpp
    test_tree_pairs.cpp
    test_tree_pairs_aabb_aabb.cpp
    test_tree_pairs_aabb_ball.cpp
    test_tree_pairs_aabb_ellipsoid.cpp
    test_tree_pairs_ball_aabb.cpp
    test_tree_pairs_ball_ball.cpp
    test_tree_pairs_ball_ellipsoid.cpp
    test_tree_pairs_ellipsoid_aabb.cpp
    test_tree_pairs_ellipsoid_ball.cpp
    test_tree_pairs_ellipsoid_ellipsoid.cpp
    test_volume_families.cpp
    test_volume_fits.cpp
    test_distances.cpp
    test_tree_distances_aabb.cpp
    test_tree_distances_ball.cpp
    test_tree_distances_ellipsoid.cpp
    test_kd_tree.cpp
    test_batch_picker.cpp
    test_simplex_mesh.cpp
    test_lp_cells.cpp
    test_plot2d.cpp
    test_plot2d_png.cpp
    test_fast_paths.cpp)
target_link_libraries(ellipsoid_tree_tests PRIVATE ellipsoid_tree::ellipsoid_tree)
target_include_directories(ellipsoid_tree_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty)
target_compile_options(ellipsoid_tree_tests PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra>)
add_test(NAME ellipsoid_tree_tests COMMAND ellipsoid_tree_tests)
