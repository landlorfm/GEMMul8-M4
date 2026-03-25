#pragma once
#include <vector>
#include <cstddef>
#include <cstdint>

namespace oz2 {
namespace cpu {

void gemm_dgemm_baseline(
    size_t m, 
    size_t n, 
    size_t k,
    const double* A, 
    size_t lda,
    const double* B, 
    size_t ldb,
    double* C, 
    size_t ldc,
    double alpha,
    double beta
);
} // namespace cpu
} // namespace oz2

