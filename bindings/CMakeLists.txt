# SPDX-License-Identifier: MIT
set(PYBIND11_FINDPYTHON ON)

# Inside a pip build, scikit-build-core provides pybind11 via find_package;
# otherwise fall back to a pinned download.
find_package(pybind11 2.12 CONFIG QUIET)
if(NOT pybind11_FOUND)
    include(FetchContent)
    FetchContent_Declare(pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.13.6
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(pybind11)
endif()

# One translation unit per tree class and per pair of node families, so the
# many tree-type combinations compile in parallel and no file is large.
pybind11_add_module(ellipsoid_tree_python
    module.cpp
    geometry.cpp
    misc.cpp
    trees_aabb.cpp
    trees_aabb_point.cpp
    trees_aabb_aabb.cpp
    trees_aabb_ball.cpp
    trees_aabb_ellipsoid.cpp
    trees_aabb_simplex.cpp
    trees_ball.cpp
    trees_ball_point.cpp
    trees_ball_aabb.cpp
    trees_ball_ball.cpp
    trees_ball_ellipsoid.cpp
    trees_ball_simplex.cpp
    trees_ellipsoid.cpp
    trees_ellipsoid_point.cpp
    trees_ellipsoid_aabb.cpp
    trees_ellipsoid_ball.cpp
    trees_ellipsoid_ellipsoid.cpp
    trees_ellipsoid_simplex.cpp
    pairs_aabb_aabb.cpp
    pairs_aabb_ball.cpp
    pairs_aabb_ellipsoid.cpp
    pairs_ball_aabb.cpp
    pairs_ball_ball.cpp
    pairs_ball_ellipsoid.cpp
    pairs_ellipsoid_aabb.cpp
    pairs_ellipsoid_ball.cpp
    pairs_ellipsoid_ellipsoid.cpp)
target_link_libraries(ellipsoid_tree_python PRIVATE ellipsoid_tree::ellipsoid_tree)
set_target_properties(ellipsoid_tree_python PROPERTIES OUTPUT_NAME ellipsoid_tree)

if(SKBUILD)
    install(TARGETS ellipsoid_tree_python LIBRARY DESTINATION .)
endif()
