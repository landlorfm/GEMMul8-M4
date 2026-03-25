#pragma once
#ifndef OZ2_CPU_SCALING_FAST_HPP
#define OZ2_CPU_SCALING_FAST_HPP

#include <cstddef>
#include <cstdint>

#include "../common/ozaki_traits.hpp"

namespace oz2 {
namespace cpu {
namespace fast {


// void scaling_fast_fp64(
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

void scaling_fast_fp64(
    const CublasOperation op_A,
    const CublasOperation op_B,
    const size_t m,
    const size_t n,
    const size_t k,
    unsigned num_moduli,
    const double* A,
    const size_t lda,
    int8_t* A8i,
    const size_t lda8i,
    const size_t incA8i,
    int16_t* sftA,
    const double* B,
    const size_t ldb,
    int8_t* B8i,
    const size_t ldb8i,
    const size_t incB8i,
    int16_t* sftB,
    const unsigned table_idx,     // index for table
    const bool skip_scalA,        // false (unskip scaling_A) or true (skip scaling_A)
    const bool skip_scalB         // false (unskip scaling_B) or true (skip scaling_B)
);


// void scalingA_no_transpose_cpu(
//     size_t m,           // 行数
//     size_t k,           // 列数
//     size_t num_moduli,
//     const double* A,    // 输入矩阵，行主序存储
//     size_t lda,         // 输入矩阵的列数（行主序）
//     int8_t* A8i,        // 输出矩阵，行主序存储
//     size_t lda8i,       // 输出矩阵的列数（行主序）
//     size_t incA8i,      // 模数之间的偏移量
//     int16_t* sftA,      // 每行的缩放因子
//     float log2P
// );

template <int ITER>
void scalingB_cpu(
    size_t k,
    size_t n,
    size_t num_moduli,
    const double* B,
    size_t ldb,
    int8_t* B8i,
    size_t ldb8i,
    size_t incB8i,
    const int16_t* sftB
);


int16_t compute_sft_fp64_exact(
    double amax,
    double vecnrm,
    float log2P
);

} // namespace fast
} // namespace cpu
} // namespace oz2

#endif // OZ2_CPU_SCALING_FAST_HPP
