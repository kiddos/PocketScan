cmake_minimum_required(VERSION 3.22.1)
project("pocketscan" LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    add_compile_options(-O3 -ffast-math -fno-finite-math-only -march=armv8.2-a+fp16+dotprod -fvisibility=hidden)
else()
    add_compile_options(-O3 -ffast-math -fno-finite-math-only -fvisibility=hidden)
endif()

if(ANDROID)
    find_package(OpenMP REQUIRED)
else()
    find_package(OpenMP QUIET)
endif()

# Fetch Eigen 3.4.0 header-only library via CMake FetchContent
include(FetchContent)
set(POCKETSCAN_FETCH_TIMESTAMP_ARGS "")
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    set(POCKETSCAN_FETCH_TIMESTAMP_ARGS DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
endif()

FetchContent_Declare(
    eigen3
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    ${POCKETSCAN_FETCH_TIMESTAMP_ARGS}
)
FetchContent_GetProperties(eigen3)
if(NOT eigen3_POPULATED)
    FetchContent_Populate(eigen3)
endif()

get_filename_component(POCKETSCAN_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

# Provide Eigen3Config.cmake so g2o's find_package(Eigen3 3.3 REQUIRED)
# resolves to PocketScan's FetchContent Eigen 3.4.0 on both Android NDK and host builds.
set(POCKETSCAN_EIGEN3_CMAKE_DIR "${CMAKE_CURRENT_BINARY_DIR}/eigen3_cmake")
file(MAKE_DIRECTORY "${POCKETSCAN_EIGEN3_CMAKE_DIR}")
file(WRITE "${POCKETSCAN_EIGEN3_CMAKE_DIR}/Eigen3Config.cmake"
    "if(NOT TARGET Eigen3::Eigen)\n"
    "  add_library(Eigen3::Eigen INTERFACE IMPORTED)\n"
    "  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES \"${eigen3_SOURCE_DIR}\")\n"
    "endif()\n"
    "set(Eigen3_FOUND TRUE)\n"
    "set(Eigen3_VERSION \"3.4.0\")\n"
    "set(EIGEN3_VERSION_STRING \"3.4.0\")\n"
    "set(EIGEN3_INCLUDE_DIR \"${eigen3_SOURCE_DIR}\")\n"
    "set(EIGEN3_INCLUDE_DIRS \"${eigen3_SOURCE_DIR}\")\n"
)
file(WRITE "${POCKETSCAN_EIGEN3_CMAKE_DIR}/Eigen3ConfigVersion.cmake"
    "set(PACKAGE_VERSION \"3.4.0\")\n"
    "set(PACKAGE_VERSION_COMPATIBLE TRUE)\n"
    "set(PACKAGE_VERSION_EXACT TRUE)\n"
)
set(Eigen3_DIR "${POCKETSCAN_EIGEN3_CMAKE_DIR}" CACHE PATH "" FORCE)
set(EIGEN3_INCLUDE_DIR "${eigen3_SOURCE_DIR}" CACHE PATH "" FORCE)
list(APPEND CMAKE_FIND_ROOT_PATH "${POCKETSCAN_EIGEN3_CMAKE_DIR}")

# Configure minimal static Abseil C++ (LTS 20250814.1) for flat_hash_map/flat_hash_set
set(ABSL_PROPAGATE_CXX_STD ON CACHE BOOL "" FORCE)
set(ABSL_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(ABSL_BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    abseil
    URL https://github.com/abseil/abseil-cpp/releases/download/20250814.1/abseil-cpp-20250814.1.tar.gz
    URL_HASH SHA256=1692f77d1739bacf3f94337188b78583cf09bab7e420d2dc6c5605a4f86785a1
    ${POCKETSCAN_FETCH_TIMESTAMP_ARGS}
)
FetchContent_GetProperties(abseil)
if(NOT abseil_POPULATED)
    FetchContent_Populate(abseil)
    add_subdirectory("${abseil_SOURCE_DIR}" "${abseil_BINARY_DIR}" EXCLUDE_FROM_ALL)
endif()

set(POCKETSCAN_ABSL_LIBS
    absl::flat_hash_map
    absl::flat_hash_set
    absl::hash
)

# Configure BSD-only static g2o targets
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(G2O_USE_LGPL_LIBS OFF CACHE BOOL "" FORCE)
set(G2O_USE_CHOLMOD OFF CACHE BOOL "" FORCE)
set(G2O_USE_CSPARSE OFF CACHE BOOL "" FORCE)
set(G2O_USE_OPENGL OFF CACHE BOOL "" FORCE)
set(G2O_USE_LOGGING OFF CACHE BOOL "" FORCE)
set(G2O_USE_OPENMP OFF CACHE BOOL "" FORCE)
set(G2O_BUILD_APPS OFF CACHE BOOL "" FORCE)
set(G2O_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(G2O_BUILD_SLAM2D_TYPES OFF CACHE BOOL "" FORCE)
set(G2O_BUILD_SLAM3D_TYPES ON CACHE BOOL "" FORCE)
set(G2O_BUILD_SLAM3D_ADDON_TYPES OFF CACHE BOOL "" FORCE)
set(G2O_BUILD_SBA_TYPES ON CACHE BOOL "" FORCE)
set(G2O_BUILD_ICP_TYPES ON CACHE BOOL "" FORCE)
set(G2O_BUILD_SIM3_TYPES ON CACHE BOOL "" FORCE)
set(BUILD_UNITTESTS OFF CACHE BOOL "" FORCE)
set(G2O_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(DO_SSE_AUTODETECT OFF CACHE BOOL "" FORCE)
set(DISABLE_SSE2 ON CACHE BOOL "" FORCE)
set(DISABLE_SSE3 ON CACHE BOOL "" FORCE)
set(DISABLE_SSE4_1 ON CACHE BOOL "" FORCE)
set(DISABLE_SSE4_2 ON CACHE BOOL "" FORCE)
set(DISABLE_SSE4_A ON CACHE BOOL "" FORCE)

FetchContent_Declare(
    g2o
    URL https://github.com/RainerKuemmerle/g2o/archive/refs/tags/20241228_git.tar.gz
    URL_HASH SHA256=d691ead69184ebbb8256c9cd9f4121d1a880b169370efc0554dd31a64802a452
    ${POCKETSCAN_FETCH_TIMESTAMP_ARGS}
)
FetchContent_GetProperties(g2o)
if(NOT g2o_POPULATED)
    FetchContent_Populate(g2o)
    add_subdirectory("${g2o_SOURCE_DIR}" "${g2o_BINARY_DIR}" EXCLUDE_FROM_ALL)
endif()
foreach(_g2o_tgt core stuff solver_eigen types_slam3d types_sba types_icp types_sim3)
    if(TARGET ${_g2o_tgt} AND NOT TARGET g2o::${_g2o_tgt})
        add_library(g2o::${_g2o_tgt} ALIAS ${_g2o_tgt})
    endif()
endforeach()

# Configure minimal BSD-3-Clause static Ceres Solver 2.2.0 (Eigen-only dense solver, miniglog)
set(MINIGLOG ON CACHE BOOL "" FORCE)
set(GFLAGS OFF CACHE BOOL "" FORCE)
set(LAPACK OFF CACHE BOOL "" FORCE)
set(SUITESPARSE OFF CACHE BOOL "" FORCE)
set(ACCELERATESPARSE OFF CACHE BOOL "" FORCE)
set(EIGENSPARSE OFF CACHE BOOL "" FORCE)
set(EIGENMETIS OFF CACHE BOOL "" FORCE)
set(USE_CUDA OFF CACHE BOOL "" FORCE)
set(PROVIDE_DOCS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(SCHUR_SPECIALIZATIONS OFF CACHE BOOL "" FORCE)
set(CUSTOM_BLAS ON CACHE BOOL "" FORCE)
set(CERES_THREADING_MODEL "NO_THREADS" CACHE STRING "" FORCE)
set(EXPORT_BUILD_DIR OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    ceres_solver
    URL https://github.com/ceres-solver/ceres-solver/archive/refs/tags/2.2.0.tar.gz
    URL_HASH SHA256=12efacfadbfdc1bbfa203c236e96f4d3c210bed96994288b3ff0c8e7c6f350d4
    ${POCKETSCAN_FETCH_TIMESTAMP_ARGS}
)
FetchContent_GetProperties(ceres_solver)
if(NOT ceres_solver_POPULATED)
    FetchContent_Populate(ceres_solver)
    add_subdirectory("${ceres_solver_SOURCE_DIR}" "${ceres_solver_BINARY_DIR}" EXCLUDE_FROM_ALL)
endif()
if(TARGET ceres_internal)
    target_compile_options(ceres_internal PRIVATE -fno-fast-math)
endif()
if(TARGET ceres)
    target_compile_options(ceres PRIVATE -fno-fast-math)
endif()

# Minimal BSD-2-Clause VLFeat SIFT static library (pure C, portable across host & Android NDK)
FetchContent_Declare(
    vlfeat
    URL https://github.com/vlfeat/vlfeat/archive/refs/tags/v0.9.21.tar.gz
    URL_HASH SHA256=221d7fb5103f004cc90201307fd1acb080c0caf5c2c26435ba1d5307c07e8cce
    ${POCKETSCAN_FETCH_TIMESTAMP_ARGS}
)
FetchContent_GetProperties(vlfeat)
if(NOT vlfeat_POPULATED)
    FetchContent_Populate(vlfeat)
endif()
set(POCKETSCAN_VLFEAT_DIR "${vlfeat_SOURCE_DIR}/vl")
# Upstream VLFeat v0.9.21 emits .symver memcpy@GLIBC_2.2.5 whenever __linux__ is defined,
# which breaks Android NDK (Bionic) linking. Guard it with !defined(__ANDROID__).
file(READ "${POCKETSCAN_VLFEAT_DIR}/host.h" _vlfeat_host_h)
string(REPLACE
    "#if defined(VL_COMPILER_GNUC) & defined(VL_OS_LINUX) & ! defined(__DOXYGEN__)"
    "#if defined(VL_COMPILER_GNUC) & defined(VL_OS_LINUX) & !defined(__ANDROID__) & ! defined(__DOXYGEN__)"
    _vlfeat_host_h "${_vlfeat_host_h}")
file(WRITE "${POCKETSCAN_VLFEAT_DIR}/host.h" "${_vlfeat_host_h}")
add_library(vlfeat_sift STATIC
    "${POCKETSCAN_VLFEAT_DIR}/generic.c"
    "${POCKETSCAN_VLFEAT_DIR}/host.c"
    "${POCKETSCAN_VLFEAT_DIR}/imopv.c"
    "${POCKETSCAN_VLFEAT_DIR}/mathop.c"
    "${POCKETSCAN_VLFEAT_DIR}/random.c"
    "${POCKETSCAN_VLFEAT_DIR}/sift.c"
    "${POCKETSCAN_VLFEAT_DIR}/stringop.c"
)
target_include_directories(vlfeat_sift PUBLIC "${POCKETSCAN_VLFEAT_DIR}")
target_compile_definitions(vlfeat_sift PRIVATE VL_DISABLE_AVX VL_DISABLE_SSE2 VL_DISABLE_OPENMP)
target_compile_options(vlfeat_sift PRIVATE -Wno-unused-parameter -Wno-sign-compare -Wno-unused-variable -Wno-unused-function)
find_package(Threads REQUIRED)
target_link_libraries(vlfeat_sift PUBLIC Threads::Threads)

set(POCKETSCAN_POSE_GRAPH_SOURCES
    src/se3_math.cpp
    src/sift_features.cpp
    src/ac_ransac.cpp
    src/icp_surface_cloud.cpp
    src/icp_depth_system.cpp
    src/icp_sift_alignment.cpp
    src/icp_ceres_solver.cpp
    src/icp_verification.cpp
    src/projective_icp.cpp
    src/pose_graph.cpp
    src/loop_closure_icp_refiner.cpp
    src/g2o_bundle_adjuster.cpp
    src/sift_anchor_estimator.cpp
)

set(POCKETSCAN_DEPTH_SOURCES
    src/tflite_flatbuffer_utils.cpp
    src/depth_estimator.cpp
)
if(ANDROID)
    list(APPEND POCKETSCAN_DEPTH_SOURCES
        src/depth_backend_litert.cpp
    )
else()
    list(APPEND POCKETSCAN_DEPTH_SOURCES
        src/tflite_host_stub.cpp
        src/depth_backend_tflite.cpp
    )
endif()

set(POCKETSCAN_G2O_LIBS
    g2o::core
    g2o::stuff
    g2o::solver_eigen
    g2o::types_slam3d
    g2o::types_sba
    g2o::types_icp
    g2o::types_sim3
    Ceres::ceres
    vlfeat_sift
)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${eigen3_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/arcore/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert_c_api
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/headers
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/headers/external/org_tensorflow
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/open3d/include
)

# Fetch stb (used by KeyframeRecorder on Android & host, plus host tests/tools)
FetchContent_Declare(
    stb
    URL https://github.com/nothings/stb/archive/f58f558c120e9b32c217290b80bad1a0729fbb2c.tar.gz
    ${POCKETSCAN_FETCH_TIMESTAMP_ARGS}
)
FetchContent_MakeAvailable(stb)
include_directories(${stb_SOURCE_DIR})

# Open3D mobile static library
add_library(Open3D STATIC
    third_party/open3d/src/open3d_mobile.cpp
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(Open3D PUBLIC OpenMP::OpenMP_CXX)
endif()

# Mesh reconstruction (modular mesh_export/ strategies + isolated Screened Poisson TU)
set(POCKETSCAN_POISSON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/poisson_recon")
add_library(pocketscan_poisson_recon STATIC
    src/mesh_export/screened_poisson.cpp
)
target_include_directories(pocketscan_poisson_recon PRIVATE
    "${POCKETSCAN_POISSON_DIR}"
)
if(ANDROID)
    target_include_directories(pocketscan_poisson_recon PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/poisson_shim"
    )
endif()
target_compile_definitions(pocketscan_poisson_recon PRIVATE RELEASE)
target_compile_options(pocketscan_poisson_recon PRIVATE
    -fno-fast-math -Wno-unused-parameter -Wno-sign-compare -Wno-unused-variable -Wno-deprecated-declarations -Wno-reorder
)
target_link_libraries(pocketscan_poisson_recon PUBLIC Open3D ${POCKETSCAN_ABSL_LIBS})
if(OpenMP_CXX_FOUND)
    target_link_libraries(pocketscan_poisson_recon PUBLIC OpenMP::OpenMP_CXX)
endif()

add_library(pocketscan_mesh_recon STATIC
    src/mesh_export/mesh_reconstructor_registry.cpp
    src/mesh_export/mesh_topology.cpp
    src/mesh_export/volumetric_utils.cpp
    src/mesh_export/mesh_io.cpp
    src/mesh_export/standard_tsdf_reconstructor.cpp
    src/mesh_export/tabletop_solid_reconstructor.cpp
    src/mesh_export/solidified_shell_reconstructor.cpp
    src/mesh_export/cutaway_solid_reconstructor.cpp
)
target_link_libraries(pocketscan_mesh_recon
    PUBLIC Open3D ${POCKETSCAN_ABSL_LIBS}
    PRIVATE pocketscan_poisson_recon
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pocketscan_mesh_recon PUBLIC OpenMP::OpenMP_CXX)
endif()

if(ANDROID)
    # Import ARCore Native C SDK
    add_library(arcore_sdk_c SHARED IMPORTED)
    set_target_properties(arcore_sdk_c PROPERTIES IMPORTED_LOCATION
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/arcore/jni/${ANDROID_ABI}/libarcore_sdk_c.so")

    # Import LiteRT 2.x Runtime (CompiledModel C API; GPU accelerator libLiteRtClGlAccelerator.so is loaded dynamically)
    add_library(litert_runtime SHARED IMPORTED)
    set_target_properties(litert_runtime PROPERTIES IMPORTED_LOCATION
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/jni/${ANDROID_ABI}/libLiteRt.so")

    set_target_properties(Open3D PROPERTIES
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/open3d/lib/${ANDROID_ABI}"
    )

    add_library(${CMAKE_PROJECT_NAME} SHARED
        src/jni_bridge.cpp
        src/reconstruction_pipeline.cpp
        src/keyframe_recorder.cpp
        src/multiview_depth_refiner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/tsdf_volume_manager.cpp
        ${POCKETSCAN_POSE_GRAPH_SOURCES}
    )

    target_link_options(${CMAKE_PROJECT_NAME} PRIVATE -static-openmp)

    target_link_libraries(${CMAKE_PROJECT_NAME}
        android
        camera2ndk
        mediandk
        GLESv3
        EGL
        log
        OpenMP::OpenMP_CXX
        arcore_sdk_c
        litert_runtime
        Open3D
        pocketscan_mesh_recon
        ${POCKETSCAN_ABSL_LIBS}
        ${POCKETSCAN_G2O_LIBS}
    )
endif()

if(NOT ANDROID)
    set(POCKETSCAN_DEFAULT_BUILD_TESTS ON)
else()
    set(POCKETSCAN_DEFAULT_BUILD_TESTS OFF)
endif()
option(POCKETSCAN_BUILD_TESTS "Build PocketScan GoogleTest native unit tests" ${POCKETSCAN_DEFAULT_BUILD_TESTS})
option(POCKETSCAN_BUILD_TOOLS "Build PocketScan host benchmark/evaluation tools" ${POCKETSCAN_DEFAULT_BUILD_TESTS})

if(POCKETSCAN_BUILD_TESTS OR POCKETSCAN_BUILD_TOOLS)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/tests)
endif()

if(POCKETSCAN_BUILD_TESTS)
    enable_testing()
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    add_executable(pocketscan_capture_preprocess_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/intrinsics_test.cpp
        tests/lock_free_ring_buffer_test.cpp
        tests/image_preprocess_test.cpp
        tests/arcore_tracker_test.cpp
        tests/capture_preprocess_integration_test.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_capture_preprocess_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
    )
    target_include_directories(pocketscan_capture_preprocess_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_capture_preprocess_tests
        PRIVATE
        vlfeat_sift
        ${POCKETSCAN_ABSL_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_capture_preprocess_tests PRIVATE arcore_sdk_c log)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_capture_preprocess_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    include(GoogleTest)
    gtest_discover_tests(pocketscan_capture_preprocess_tests)

    add_executable(pocketscan_depth_alignment_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/depth_estimator_test.cpp
        tests/tflite_flatbuffer_utils_test.cpp
        tests/metric_depth_aligner_test.cpp
        tests/depth_alignment_integration_test.cpp
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_depth_alignment_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_depth_alignment_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_depth_alignment_tests
        PRIVATE
        vlfeat_sift
        ${POCKETSCAN_ABSL_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_depth_alignment_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_depth_alignment_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_depth_alignment_tests)

    add_executable(pocketscan_depth_benchmark_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/depth_estimator_benchmark_test.cpp
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_depth_benchmark_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_depth_benchmark_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_depth_benchmark_tests
        PRIVATE
        vlfeat_sift
        ${POCKETSCAN_ABSL_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_depth_benchmark_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_depth_benchmark_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_depth_benchmark_tests)

    add_executable(pocketscan_tsdf_pose_graph_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/tsdf_volume_manager_test.cpp
        tests/pose_graph_optimizer_test.cpp
        tests/tsdf_pose_graph_integration_test.cpp
        src/tsdf_volume_manager.cpp
        ${POCKETSCAN_POSE_GRAPH_SOURCES}
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_tsdf_pose_graph_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_tsdf_pose_graph_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_tsdf_pose_graph_tests
        PRIVATE
        Open3D
        pocketscan_mesh_recon
        ${POCKETSCAN_G2O_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_tsdf_pose_graph_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_tsdf_pose_graph_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_tsdf_pose_graph_tests)

    add_executable(pocketscan_mesh_post_processing_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/mesh_post_processing_test.cpp
        tests/mesh_reconstruction_test.cpp
        src/tsdf_volume_manager.cpp
        ${POCKETSCAN_POSE_GRAPH_SOURCES}
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_mesh_post_processing_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_mesh_post_processing_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_mesh_post_processing_tests
        PRIVATE
        Open3D
        pocketscan_mesh_recon
        ${POCKETSCAN_G2O_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_mesh_post_processing_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_mesh_post_processing_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_mesh_post_processing_tests)

    add_executable(pocketscan_pipeline_jni_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/benchmark_reconstruction_pipeline.cpp
        tests/reconstruction_pipeline_jni_test.cpp
        tests/keyframe_recorder_test.cpp
        src/jni_bridge.cpp
        src/reconstruction_pipeline.cpp
        src/keyframe_recorder.cpp
        src/multiview_depth_refiner.cpp
        src/tsdf_volume_manager.cpp
        ${POCKETSCAN_POSE_GRAPH_SOURCES}
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_pipeline_jni_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_pipeline_jni_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_pipeline_jni_tests
        PRIVATE
        Open3D
        pocketscan_mesh_recon
        ${POCKETSCAN_G2O_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_pipeline_jni_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_pipeline_jni_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_pipeline_jni_tests)

    add_executable(pocketscan_scan_config_engine_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/benchmark_reconstruction_pipeline.cpp
        tests/scan_config_engine_test.cpp
        src/jni_bridge.cpp
        src/reconstruction_pipeline.cpp
        src/keyframe_recorder.cpp
        src/multiview_depth_refiner.cpp
        src/tsdf_volume_manager.cpp
        ${POCKETSCAN_POSE_GRAPH_SOURCES}
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_scan_config_engine_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_scan_config_engine_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_scan_config_engine_tests
        PRIVATE
        Open3D
        pocketscan_mesh_recon
        ${POCKETSCAN_G2O_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_scan_config_engine_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_scan_config_engine_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_scan_config_engine_tests)

    add_executable(pocketscan_quality_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/benchmark_reconstruction_pipeline.cpp
        tests/reconstruction_quality_test.cpp
        tests/multiview_depth_refiner_test.cpp
        src/reconstruction_pipeline.cpp
        src/keyframe_recorder.cpp
        src/multiview_depth_refiner.cpp
        src/tsdf_volume_manager.cpp
        ${POCKETSCAN_POSE_GRAPH_SOURCES}
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_quality_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_quality_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_quality_tests
        PRIVATE
        Open3D
        pocketscan_mesh_recon
        ${POCKETSCAN_G2O_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_quality_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_quality_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_quality_tests)

    add_executable(pocketscan_table_scene_integration_tests
        tests/test_helpers.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/table_scene_integration_test.cpp
        src/tsdf_volume_manager.cpp
        ${POCKETSCAN_POSE_GRAPH_SOURCES}
        ${POCKETSCAN_DEPTH_SOURCES}
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_table_scene_integration_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
        POCKETSCAN_TEST_DEPTH_CACHE_DIR="${CMAKE_BINARY_DIR}/test_depth_cache/table_scene"
    )
    target_include_directories(pocketscan_table_scene_integration_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_table_scene_integration_tests
        PRIVATE
        Open3D
        pocketscan_mesh_recon
        ${POCKETSCAN_G2O_LIBS}
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_table_scene_integration_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_table_scene_integration_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_table_scene_integration_tests)
endif()

if(POCKETSCAN_BUILD_TOOLS)
    add_executable(pocketscan_pipeline_runner
        tools/pipeline_runner.cpp
        tests/benchmark_arcore_tracker.cpp
        tests/benchmark_reconstruction_pipeline.cpp
        src/reconstruction_pipeline.cpp
        src/keyframe_recorder.cpp
        src/multiview_depth_refiner.cpp
        src/arcore_tracker.cpp
        ${POCKETSCAN_DEPTH_SOURCES}
        src/image_preprocess_neon.cpp
        src/metric_depth_aligner.cpp
        ${POCKETSCAN_POSE_GRAPH_SOURCES}
        src/tsdf_volume_manager.cpp
    )
    target_include_directories(pocketscan_pipeline_runner PRIVATE
        ${stb_SOURCE_DIR}
    )
    target_link_libraries(pocketscan_pipeline_runner
        PRIVATE
        Open3D
        pocketscan_mesh_recon
        ${POCKETSCAN_G2O_LIBS}
    )
    if(ANDROID)
        target_link_libraries(pocketscan_pipeline_runner PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_pipeline_runner PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
