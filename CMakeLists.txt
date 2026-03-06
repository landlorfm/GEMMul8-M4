cmake_minimum_required(VERSION 3.16)
project(GEMMul8_M4 LANGUAGES CXX)

# ---------------------------------------
# Global config
# ---------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------
# Options
# ---------------------------------------
option(OZ2_ENABLE_FAST "Enable fast mode" ON)
option(OZ2_ENABLE_ACCU "Enable accu mode" ON)

# ---------------------------------------
# CPU Ozaki II library (Phase 1)
# ---------------------------------------
# 1. 首先，创建库目标
add_library(oz2_cpu STATIC
    src/cpu/cpu_dgemm_baseline.cpp
    src/cpu/cpu_scaling_fast.cpp
    src/cpu/cpu_scaling_accu.cpp
    src/cpu/cpu_conv32i_2_8i.cpp
    src/cpu/cpu_inverse_scaling.cpp
    src/cpu/cpu_gemm_os2_origin.cpp
    src/sme/sme_kernel.s
)

# 2. 为目标设置包含目录
target_include_directories(oz2_cpu
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)


# ---------------------------------------
# BLAS / Accelerate 链接配置
# ---------------------------------------
if(APPLE)
    # macOS 环境：Accelerate 框架包含了所有的 cblas_* 接口
    message(STATUS "Configuring for macOS: Using Accelerate Framework")
    
    # 查找框架路径
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    
    # 宏定义，方便在代码中做条件编译
    target_compile_definitions(oz2_cpu PRIVATE USE_ACCELERATE ACCELERATE_NEW_LAPACK)
    
    # 链接 Accelerate
    target_link_libraries(oz2_cpu PUBLIC 
        ${ACCELERATE_FRAMEWORK}
        ${VECLIB_FRAMEWORK}
    )
    
    # 针对 Apple M4 的特定优化选项
    target_compile_options(oz2_cpu PRIVATE
        -Wall -Wextra -Wno-unused-parameter 
        -fno-fast-math 
        -mcpu=apple-m4
        -O3 -march=native
    )

    # 强制指定 arm64 架构链接
    set_target_properties(oz2_cpu PROPERTIES LINK_FLAGS "-framework Accelerate")
else()
    # 非 macOS 环境：使用标准 find_package 查找 BLAS
    # 注意：cblas_gemm_s8u8s32 在标准 BLAS (如 OpenBLAS) 中不存在
    find_package(BLAS REQUIRED)
    message(STATUS "Configuring for Linux/Others: Using Generic BLAS")
    
    target_compile_definitions(oz2_cpu PRIVATE USE_BLAS)
    target_link_libraries(oz2_cpu PUBLIC BLAS::BLAS)
    
    target_compile_options(oz2_cpu PRIVATE -Wall -Wextra -O3)
endif()


# 4. 设置编译选项（必须在目标创建之后）
target_compile_options(oz2_cpu PRIVATE
    -Wall -Wextra -Wno-unused-parameter -fno-fast-math -mcpu=apple-m4
)

# ---------------------------------------
# Phase 1 correctness test
# ---------------------------------------
add_executable(test_correctness
    tests/test_correctness.cpp
    #tests/unit/cpu/test_compute_sft.cpp
    #tests/unit/cpu/hex_float_literal_test.cpp
)

target_link_libraries(test_correctness
    PRIVATE
        oz2_cpu
)

# ---------------------------------------
# Enable testing
# ---------------------------------------
enable_testing()
add_test(NAME phase1_correctness
         COMMAND test_correctness)