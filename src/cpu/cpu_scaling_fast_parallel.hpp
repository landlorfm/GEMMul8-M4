// =============================================================================
// cpu_scaling_fast_parallel.hpp — Part1 Scaling GCD 并行版
// =============================================================================
//
// 并行策略（基于完整依赖分析）：
//
// 【安全性证明】
//   scalingA：行 row 只访问 A[row*lda:+k]、sftA[row]、A8i[row*lda8i:+k] 
//              及 A8i[j*incA8i + row*lda8i:+k]（j=0..num_moduli-1）
//              不同行之间读写地址完全不重叠 → 行间无依赖
//
//   scalingB：列 col 只访问 B[0:k:ldb+col]、sftB[col]、B8i[col*ldb8i:+k]
//              及 B8i[j*incB8i + col*ldb8i:+k]（j=0..num_moduli-1）
//              不同列之间读写地址完全不重叠 → 列间无依赖
//
//   A 与 B：scalingA 不访问 B8i/sftB，scalingB 不访问 A8i/sftA
//           → A scaling 与 B scaling 完全独立，可同时执行
//
// 【并行方案】
//   4 路 GCD 任务（dispatch_apply on serial-compatible concurrent queue）：
//     Task 0: scalingA 行 [0,   m/2)
//     Task 1: scalingA 行 [m/2, m)
//     Task 2: scalingB 列 [0,   n/2)
//     Task 3: scalingB 列 [n/2, n)
//
// 【accu 模式额外说明】
//   accu 模式的 scaling_launch 先读 C32i 计算 sft，再调 scalingA/scalingB
//   C32i 在 compute_sft_rowwise/colwise_cpu 阶段是只读的（各行/列独立）
//   → 相同的并行策略同样适用
//
// =============================================================================

#pragma once

#include <cstdint>
#include <cstddef>
#include <dispatch/dispatch.h>   // GCD，仅 Apple 平台

#include "../common/ozaki_traits.hpp"
#include "../common/ozaki_math.hpp"
#include "../common/table.hpp"
#include "cpu_scaling_fast.hpp"

namespace oz2 {
namespace cpu {
namespace fast {

// =============================================================================
// 内部：scalingA 的行范围版本
// 与 scalingA_no_transpose_cpu 完全相同，增加 row_begin/row_end 参数
// =============================================================================
template <int ITER>
static inline void scalingA_rows(
    size_t row_begin, size_t row_end,   // 处理行 [row_begin, row_end)
    size_t k,
    size_t num_moduli,
    const double* A,
    size_t lda,
    int8_t* A8i,
    size_t lda8i,
    size_t incA8i,
    int16_t* sftA,
    float log2P
) {
    for (size_t row = row_begin; row < row_end; ++row) {
        const double* row_ptr = A + row * lda;

        auto stats = compute_row_stats(k, row_ptr, lda);
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftA[row] = -sft;

        int8_t* out = A8i + row * lda8i;
        for (size_t col = 0; col < k; ++col) {
            double q = double2int_fp(row_ptr[col], sft);
            out[col] = mod_8i_256<ITER>(q);
            for (size_t j = 1; j < num_moduli; ++j) {
                auto val = table::readtab(j - 1);
                out[j * incA8i + col] = mod_8i<ITER>(q, val);
            }
        }
    }
}

// =============================================================================
// 内部：scalingB（转置）的列范围版本
// 与 scalingB_cpu 完全相同，增加 col_begin/col_end 参数
// =============================================================================
template <int ITER>
static inline void scalingB_cols(
    size_t col_begin, size_t col_end,   // 处理列 [col_begin, col_end)
    size_t k,
    size_t num_moduli,
    const double* B,
    size_t ldb,
    int8_t* B8i,
    size_t ldb8i,
    size_t incB8i,
    int16_t* sftB,
    float log2P
) {
    for (size_t col = col_begin; col < col_end; ++col) {
        // 计算该列的统计信息（按列跨行访问）
        auto stats = compute_col_stats(k, B + col, ldb);
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftB[col] = -sft;

        // 缩放并转置写出：B8i[col*ldb8i + col_out] = scaled(B[col_out*ldb + col])
        for (size_t row_out = 0; row_out < k; ++row_out) {
            double q = double2int_fp(B[row_out * ldb + col], sft);
            B8i[col * ldb8i + row_out] = mod_8i_256<ITER>(q);
            for (size_t j = 1; j < num_moduli; ++j) {
                auto val = table::readtab(j - 1);
                B8i[j * incB8i + col * ldb8i + row_out] = mod_8i<ITER>(q, val);
            }
        }
    }
}

// =============================================================================
// 并行 scaling_launch（4 路 GCD）
// 替换原 scaling_launch_cpu，接口完全相同
// =============================================================================
template <int ITER>
static void scaling_launch_parallel(
    CublasOperation op_A,
    CublasOperation op_B,
    size_t m, size_t n, size_t k,
    size_t num_moduli,
    const double* A, size_t lda,
    int8_t* A8i, size_t lda8i, size_t incA8i, int16_t* sftA,
    const double* B, size_t ldb,
    int8_t* B8i, size_t ldb8i, size_t incB8i, int16_t* sftB,
    float log2P,
    bool skip_scalA, bool skip_scalB
) {
    // 分界点
    const size_t mA = m / 2;           // scalingA 分割点
    const size_t nB = n / 2;           // scalingB 分割点

    // 用 dispatch_group 等待全部4个任务完成
    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t q   = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // ── Task 0: scalingA 前半行 ──────────────────────────────────
    if (!skip_scalA && op_A == CublasOperation::N) {
        dispatch_group_async(grp, q, ^{
            scalingA_rows<ITER>(
                0, mA, k, num_moduli,
                A, lda, A8i, lda8i, incA8i, sftA, log2P
            );
        });
    }

    // ── Task 1: scalingA 后半行 ──────────────────────────────────
    if (!skip_scalA && op_A == CublasOperation::N) {
        dispatch_group_async(grp, q, ^{
            scalingA_rows<ITER>(
                mA, m, k, num_moduli,
                A, lda, A8i, lda8i, incA8i, sftA, log2P
            );
        });
    }

    // ── Task 2: scalingB 前半列 ──────────────────────────────────
    if (!skip_scalB && op_B == CublasOperation::N) {
        dispatch_group_async(grp, q, ^{
            scalingB_cols<ITER>(
                0, nB, k, num_moduli,
                B, ldb, B8i, ldb8i, incB8i, sftB, log2P
            );
        });
    }

    // ── Task 3: scalingB 后半列 ──────────────────────────────────
    if (!skip_scalB && op_B == CublasOperation::N) {
        dispatch_group_async(grp, q, ^{
            scalingB_cols<ITER>(
                nB, n, k, num_moduli,
                B, ldb, B8i, ldb8i, incB8i, sftB, log2P
            );
        });
    }

    // 处理转置路径（op_A==T 或 op_B==T），串行处理（较少见）
    if (!skip_scalA && op_A != CublasOperation::N) {
        dispatch_group_async(grp, q, ^{
            // A 转置路径：按列计算 sft，然后转置写出
            // 复用 fast::scalingB_cols（A 此时是 k×m，列数为 m）
            scalingB_cols<ITER>(
                0, m, k, num_moduli,
                A, lda, A8i, lda8i, incA8i, sftA, log2P
            );
        });
    }

    if (!skip_scalB && op_B != CublasOperation::N) {
        dispatch_group_async(grp, q, ^{
            // B 不转置路径：按行处理（B 是 n×k）
            scalingA_rows<ITER>(
                0, n, k, num_moduli,
                B, ldb, B8i, ldb8i, incB8i, sftB, log2P
            );
        });
    }

    // 等待所有任务完成
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    dispatch_release(grp);
}

// =============================================================================
// 公开接口：scaling_fast_fp64_parallel
// 与原 scaling_fast_fp64 接口完全相同，内部使用并行版本
// =============================================================================
inline void scaling_fast_fp64_parallel(
    const CublasOperation op_A,
    const CublasOperation op_B,
    const size_t m, const size_t n, const size_t k,
    unsigned num_moduli,
    const double* A, const size_t lda,
    int8_t* A8i, const size_t lda8i, const size_t incA8i, int16_t* sftA,
    const double* B, const size_t ldb,
    int8_t* B8i, const size_t ldb8i, const size_t incB8i, int16_t* sftB,
    const unsigned table_idx,
    const bool skip_scalA,
    const bool skip_scalB
) {
    const float log2P = table::fast::log2P[table_idx];

    auto dispatch = [&]<int ITER>() {
        scaling_launch_parallel<ITER>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            log2P, skip_scalA, skip_scalB
        );
    };

    if      (num_moduli <= threshold<double>::iter1) dispatch.template operator()<1>();
    else if (num_moduli <= threshold<double>::iter2) dispatch.template operator()<2>();
    else if (num_moduli <= threshold<double>::iter3) dispatch.template operator()<3>();
    else                                             dispatch.template operator()<4>();
}

} // namespace fast
} // namespace cpu
} // namespace oz2