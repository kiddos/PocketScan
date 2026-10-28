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
FetchContent_Declare(
    eigen3
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
)
FetchContent_GetProperties(eigen3)
if(NOT eigen3_POPULATED)
    FetchContent_Populate(eigen3)
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${eigen3_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/arcore/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/headers
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/headers/external/org_tensorflow
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/open3d/include
)

# Open3D mobile static library
add_library(Open3D STATIC
    third_party/open3d/src/open3d_mobile.cpp
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(Open3D PUBLIC OpenMP::OpenMP_CXX)
endif()

if(ANDROID)
    # Import ARCore Native C SDK
    add_library(arcore_sdk_c SHARED IMPORTED)
    set_target_properties(arcore_sdk_c PROPERTIES IMPORTED_LOCATION
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/arcore/jni/${ANDROID_ABI}/libarcore_sdk_c.so")

    # Import LiteRT (TFLite C & GPU Delegate)
    add_library(tflite_c SHARED IMPORTED)
    set_target_properties(tflite_c PROPERTIES IMPORTED_LOCATION
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/jni/${ANDROID_ABI}/libtensorflowlite_c.so")

    add_library(tflite_gpu_delegate SHARED IMPORTED)
    set_target_properties(tflite_gpu_delegate PROPERTIES IMPORTED_LOCATION
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/jni/${ANDROID_ABI}/libtensorflowlite_gpu_delegate.so")

    set_target_properties(Open3D PROPERTIES
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/open3d/lib/${ANDROID_ABI}"
    )

    add_library(${CMAKE_PROJECT_NAME} SHARED
        src/jni_bridge.cpp
        src/reconstruction_pipeline.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
        src/depth_estimator.cpp
        src/metric_depth_aligner.cpp
        src/tsdf_volume_manager.cpp
        src/pose_graph_optimizer.cpp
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
        tflite_c
        tflite_gpu_delegate
        Open3D
    )
endif()

if(NOT ANDROID)
    set(POCKETSCAN_DEFAULT_BUILD_TESTS ON)
else()
    set(POCKETSCAN_DEFAULT_BUILD_TESTS OFF)
endif()
option(POCKETSCAN_BUILD_TESTS "Build PocketScan GoogleTest native unit tests" ${POCKETSCAN_DEFAULT_BUILD_TESTS})

if(POCKETSCAN_BUILD_TESTS)
    enable_testing()
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

    FetchContent_Declare(
        stb
        URL https://github.com/nothings/stb/archive/f58f558c120e9b32c217290b80bad1a0729fbb2c.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest stb)

    get_filename_component(POCKETSCAN_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

    add_executable(pocketscan_step1_tests
        tests/test_helpers.cpp
        tests/intrinsics_test.cpp
        tests/lock_free_ring_buffer_test.cpp
        tests/image_preprocess_test.cpp
        tests/arcore_tracker_test.cpp
        tests/table_scene_capture_test.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_step1_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
    )
    target_include_directories(pocketscan_step1_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_step1_tests
        PRIVATE
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_step1_tests PRIVATE arcore_sdk_c log)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_step1_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    include(GoogleTest)
    gtest_discover_tests(pocketscan_step1_tests)

    add_executable(pocketscan_step2_3_tests
        tests/test_helpers.cpp
        tests/depth_estimator_test.cpp
        tests/metric_depth_aligner_test.cpp
        tests/table_scene_phase3_test.cpp
        src/depth_estimator.cpp
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_step2_3_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_step2_3_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_step2_3_tests
        PRIVATE
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_step2_3_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_step2_3_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_step2_3_tests)

    add_executable(pocketscan_depth_benchmark_tests
        tests/test_helpers.cpp
        tests/depth_estimator_benchmark_test.cpp
        src/depth_estimator.cpp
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

    add_executable(pocketscan_step4_tests
        tests/test_helpers.cpp
        tests/tsdf_volume_manager_test.cpp
        tests/pose_graph_optimizer_test.cpp
        tests/table_scene_phase4_test.cpp
        src/tsdf_volume_manager.cpp
        src/pose_graph_optimizer.cpp
        src/depth_estimator.cpp
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_step4_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_step4_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_step4_tests
        PRIVATE
        Open3D
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_step4_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_step4_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_step4_tests)

    add_executable(pocketscan_step5_1_tests
        tests/test_helpers.cpp
        tests/mesh_post_processing_phase5_1_test.cpp
        src/tsdf_volume_manager.cpp
        src/pose_graph_optimizer.cpp
        src/depth_estimator.cpp
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_step5_1_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_step5_1_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_step5_1_tests
        PRIVATE
        Open3D
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_step5_1_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_step5_1_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_step5_1_tests)

    add_executable(pocketscan_step5_2_tests
        tests/test_helpers.cpp
        tests/pipeline_jni_phase5_2_test.cpp
        src/jni_bridge.cpp
        src/reconstruction_pipeline.cpp
        src/tsdf_volume_manager.cpp
        src/pose_graph_optimizer.cpp
        src/depth_estimator.cpp
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_step5_2_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_step5_2_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_step5_2_tests
        PRIVATE
        Open3D
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_step5_2_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_step5_2_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_step5_2_tests)

    add_executable(pocketscan_step5_3_tests
        tests/test_helpers.cpp
        tests/ui_engine_phase5_3_test.cpp
        src/jni_bridge.cpp
        src/reconstruction_pipeline.cpp
        src/tsdf_volume_manager.cpp
        src/pose_graph_optimizer.cpp
        src/depth_estimator.cpp
        src/metric_depth_aligner.cpp
        src/image_preprocess_neon.cpp
        src/arcore_tracker.cpp
    )
    target_compile_definitions(pocketscan_step5_3_tests PRIVATE
        POCKETSCAN_TEST_DATA_DIR="${POCKETSCAN_ROOT_DIR}/data/table_scene"
        POCKETSCAN_MODELS_DIR="${POCKETSCAN_ROOT_DIR}/app/src/main/assets/models"
    )
    target_include_directories(pocketscan_step5_3_tests PRIVATE
        ${stb_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(pocketscan_step5_3_tests
        PRIVATE
        Open3D
        GTest::gtest_main
    )
    if(ANDROID)
        target_link_libraries(pocketscan_step5_3_tests PRIVATE
            arcore_sdk_c
            tflite_c
            tflite_gpu_delegate
            android
            log
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pocketscan_step5_3_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(pocketscan_step5_3_tests)
endif()
