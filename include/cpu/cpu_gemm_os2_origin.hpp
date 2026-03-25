#pragma once
#include <vector>
#include <cstddef>
#include <cstdint>


namespace oz2 {
    namespace cpu {
    
    void gemm_os2_fp64(
        size_t m, 
        size_t n, 
        size_t k,
        const double* A, 
        size_t lda,
        const double* B, 
        size_t ldb,
        double* C, 
        size_t ldc,
        unsigned num_moduli,
        double alpha,
        double beta,
        bool fastmode
    );

} // namespace cpu
} // namespace oz2