cmake_minimum_required(VERSION 3.16)
project(
    GEMMul8_M4_Tests
    LANGUAGES CXX
) # 建议显式声明项目名称

# 针对 macOS Homebrew 环境的特殊处理
if (APPLE)
    # 自动获取 homebrew 的 libomp 路径
    execute_process(COMMAND brew --prefix libomp
                    OUTPUT_VARIABLE HOMEBREW_LIBOMP_PREFIX
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
    
    set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp")
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp")
    set(OpenMP_C_LIB_NAMES "omp")
    set(OpenMP_CXX_LIB_NAMES "omp")
    set(OpenMP_omp_LIBRARY "${HOMEBREW_LIBOMP_PREFIX}/lib/libomp.dylib")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


# 1. 寻找 OpenMP 软件包
find_package(OpenMP REQUIRED)

# include paths
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/tests/utils
)

# ------------------------------------------------------------
# Unit Tests
# ------------------------------------------------------------
add_executable(test_scaling
    unit/test_scaling.cpp
)

target_link_libraries(test_scaling
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)

add_executable(test_mod_arithmetic
    unit/test_mod_arithmetic.cpp
)

target_link_libraries(test_mod_arithmetic
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)

add_executable(test_inverse_scaling
    unit/test_inverse_scaling.cpp
)

target_link_libraries(test_inverse_scaling
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)

add_executable(test_sme_kernel_ver
    unit/test_sme_kernel_ver.cpp
)

target_link_libraries(test_sme_kernel_ver
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)


# ------------------------------------------------------------
# Integration Test
# ------------------------------------------------------------
add_executable(test_gemm_os2
    integration/test_gemm_os2.cpp
)

target_link_libraries(test_gemm_os2
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)

add_executable(test_pipeline
    integration/test_pipeline.cpp
)

target_link_libraries(test_pipeline
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)


# ------------------------------------------------------------
# Benchmark Test
# ------------------------------------------------------------
add_executable(bench_gemm_backend
    benchmark/bench_gemm_backend.cpp
)

target_link_libraries(bench_gemm_backend
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)

add_executable(bench_scaling
    benchmark/bench_scaling.cpp
)

target_link_libraries(bench_scaling
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)


add_executable(bench_ozaki_sme_optimal
    benchmark/bench_ozaki_sme_optimal.cpp
)

target_link_libraries(bench_ozaki_sme_optimal
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)


add_executable(bench_paper_main
    benchmark/bench_paper_main.cpp
)

target_link_libraries(bench_paper_main
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)

add_executable(bench_vs_cblas
    benchmark/bench_vs_cblas.cpp
)

target_link_libraries(bench_vs_cblas
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)

add_executable(bench_sme_ablation
    benchmark/bench_sme_ablation.cpp
)

target_link_libraries(bench_sme_ablation
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)


add_executable(bench_profile_ozaki_pipeline
    benchmark/bench_profile_ozaki_pipeline.cpp
)

target_link_libraries(bench_profile_ozaki_pipeline
    PRIVATE ozaki_cpu OpenMP::OpenMP_CXX
)


# 2. 将 OpenMP 链接到你的可执行文件
# 这会自动处理头文件路径（omp.h）和编译选项（如 -fopenmp）
target_link_libraries(test_gemm_os2
    PRIVATE
    ozaki_cpu
    OpenMP::OpenMP_CXX
)

set_target_properties(bench_profile_ozaki_pipeline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/benchmark
)

set_target_properties(bench_sme_ablation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/benchmark
)

set_target_properties(bench_vs_cblas PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/benchmark
)

set_target_properties(bench_paper_main PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/benchmark
)

set_target_properties(bench_ozaki_sme_optimal PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/benchmark
)


set_target_properties(bench_gemm_backend PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/benchmark
)

set_target_properties(bench_scaling PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/benchmark
)

set_target_properties(test_gemm_os2 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/integration
)

set_target_properties(test_pipeline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/integration
)


set_target_properties(test_scaling PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/unit
)

set_target_properties(test_mod_arithmetic PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/unit
)

set_target_properties(test_inverse_scaling PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/unit
)

set_target_properties(test_sme_kernel_ver PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/unit
)