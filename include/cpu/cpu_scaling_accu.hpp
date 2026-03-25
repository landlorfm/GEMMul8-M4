#pragma once
#ifndef OZ2_CPU_SCALING_ACCU_HPP
#define OZ2_CPU_SCALING_ACCU_HPP

#include <vector>
#include <cstddef>
#include <cstdint>

#include "../common/ozaki_traits.hpp"

namespace oz2 {
namespace cpu {
namespace accu {

// void scaling_accu_fp64(
//     size_t m,
//     size_t n,
//     size_t k,
//     unsigned num_moduli,
//     const double* A,
//     size_t lda,
//     int8_t* A8i,
//     size_t lda8i,
//     size_t incA8i,
//     int16_t* sftA,
//     const double* B,
//     size_t ldb,
//     int8_t* B8i,
//     size_t ldb8i,
//     size_t incB8i,
//     int16_t* sftB
// );


void scaling_accu_fp64(
    CublasOperation op_A, 
    CublasOperation op_B, 
    size_t m,               // Number of rows of C
    size_t n,               // Number of columns of C
    size_t k,               // Inner dimension
    unsigned num_moduli,    // #moduli
    const double * A,        // input
    size_t lda,             // leading dimension
    int8_t* A8i,            // output (lda8i * m)
    int8_t* A8i_high,       // work/output (lda8i * (m+pad))
    size_t lda8i,           // leading dimension
    size_t incA8i,          // increment between the A8i
    int16_t* sftA,          // exponent of shift values for rows of A
    const double *B,             // input
    size_t ldb,             // leading dimension
    int8_t* B8i,            // output (ldb8i * n)
    int8_t* B8i_high,       // work/output (lda8i * n)
    size_t ldb8i,           // leading dimension
    size_t incB8i,          // increment between the B8i
    int16_t* sftB,          // exponent of shift values for cols of B
    int32_t* C32i,          // tmp (ldc32i * n)
    size_t ldc32i,          // ((m + 15) >> 4) << 4
    unsigned table_idx,
    bool skip_scalA,        // false (unskip scaling_A) or true (skip scaling_A)
    bool skip_scalB         // false (unskip scaling_B) or true (skip scaling_B)
);
    
} // namespace accu
} // namespace cpu
} // namespace oz2

#endif // OZ2_CPU_SCALING_ACCU_HPP
