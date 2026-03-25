add_library(ozaki_cpu

    cpu/cpu_conv32i_2_8i.cpp
    cpu/cpu_dgemm_baseline.cpp
    cpu/cpu_gemm_os2_final.cpp
    cpu/cpu_gemm_os2_origin.cpp
    cpu/cpu_gemm_os2_sme.cpp
    cpu/cpu_inverse_scaling.cpp
    cpu/cpu_scaling_accu.cpp
    #cpu/cpu_scaling_accu_parallel.hpp
    cpu/cpu_scaling_fast.cpp
    #cpu/cpu_scaling_fast_parallel.hpp

    neon/gemm_neon_int8.cpp

    sme/sme_kernel.s
)

target_include_directories(ozaki_cpu PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

# OpenMP
if(OpenMP_CXX_FOUND)
    target_link_libraries(ozaki_cpu PUBLIC OpenMP::OpenMP_CXX)
endif()

# Accelerate
if(ACCELERATE_FRAMEWORK)
    target_link_libraries(ozaki_cpu PUBLIC ${ACCELERATE_FRAMEWORK})
endif()