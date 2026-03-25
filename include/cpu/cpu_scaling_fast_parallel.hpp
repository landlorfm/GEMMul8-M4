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

// template <int ITER>
// static inline void scalingA_rows(
//     size_t row_begin,
//     size_t row_end,
//     size_t k,
//     size_t num_moduli,
//     const double* A,
//     size_t lda,
//     int8_t* A8i,
//     size_t lda8i,
//     size_t incA8i,
//     int16_t* sftA,
//     float log2P
// ) {
//     for (size_t row = row_begin; row < row_end; ++row) {

//         const double* row_ptr = A + row * lda;

//         auto stats = compute_row_stats(k, row_ptr, lda);
//         int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
//         sftA[row] = -sft;

//         int8_t* out = A8i + row * lda8i;

//         const double scale = std::ldexp(1.0, sft);
//         float64x2_t scale_v = vdupq_n_f64(scale);

//         size_t col = 0;

//         // ===== NEON vector loop =====
//         for (; col + 1 < k; col += 2) {

//             float64x2_t v = vld1q_f64(row_ptr + col);

//             float64x2_t scaled = vmulq_f64(v, scale_v);

//             int64x2_t q64 = vcvtnq_s64_f64(scaled);

//             int64_t q0 = vgetq_lane_s64(q64, 0);
//             int64_t q1 = vgetq_lane_s64(q64, 1);

//             // mod256
//             out[col]     = mod_8i_256<ITER>(q0);
//             out[col + 1] = mod_8i_256<ITER>(q1);

//             for (size_t j = 1; j < num_moduli; ++j) {

//                 auto val = table::readtab(j - 1);

//                 out[j * incA8i + col]     = mod_8i<ITER>(q0, val);
//                 out[j * incA8i + col + 1] = mod_8i<ITER>(q1, val);
//             }
//         }

//         // ===== tail =====
//         for (; col < k; ++col) {

//             double q = double2int_fp(row_ptr[col], sft);

//             out[col] = mod_8i_256<ITER>(q);

//             for (size_t j = 1; j < num_moduli; ++j) {

//                 auto val = table::readtab(j - 1);

//                 out[j * incA8i + col] = mod_8i<ITER>(q, val);
//             }
//         }
//     }
// }

// template <int ITER>
// static inline void scalingB_cols(
//     size_t col_begin,
//     size_t col_end,
//     size_t k,
//     size_t num_moduli,
//     const double* B,
//     size_t ldb,
//     int8_t* B8i,
//     size_t ldb8i,
//     size_t incB8i,
//     int16_t* sftB,
//     float log2P
// ) {
//     for (size_t col = col_begin; col < col_end; ++col) {

//         auto stats = compute_col_stats(k, B + col, ldb);

//         int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
//         sftB[col] = -sft;

//         const double scale = std::ldexp(1.0, sft);
//         float64x2_t scale_v = vdupq_n_f64(scale);

//         size_t row = 0;

//         for (; row + 1 < k; row += 2) {

//             double v0 = B[(row + 0) * ldb + col];
//             double v1 = B[(row + 1) * ldb + col];

//             float64x2_t v = {v0, v1};

//             float64x2_t scaled = vmulq_f64(v, scale_v);

//             int64x2_t q64 = vcvtnq_s64_f64(scaled);

//             int64_t q0 = vgetq_lane_s64(q64, 0);
//             int64_t q1 = vgetq_lane_s64(q64, 1);

//             B8i[col * ldb8i + row]     = mod_8i_256<ITER>(q0);
//             B8i[col * ldb8i + row + 1] = mod_8i_256<ITER>(q1);

//             for (size_t j = 1; j < num_moduli; ++j) {

//                 auto val = table::readtab(j - 1);

//                 B8i[j * incB8i + col * ldb8i + row] =
//                     mod_8i<ITER>(q0, val);

//                 B8i[j * incB8i + col * ldb8i + row + 1] =
//                     mod_8i<ITER>(q1, val);
//             }
//         }

//         for (; row < k; ++row) {

//             double q = double2int_fp(B[row * ldb + col], sft);

//             B8i[col * ldb8i + row] = mod_8i_256<ITER>(q);

//             for (size_t j = 1; j < num_moduli; ++j) {

//                 auto val = table::readtab(j - 1);

//                 B8i[j * incB8i + col * ldb8i + row] =
//                     mod_8i<ITER>(q, val);
//             }
//         }
//     }
// }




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
        const double* row_ptr = A + row*lda;
        auto stats = compute_row_stats(k, row_ptr, lda);
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftA[row] = -sft;

        int8_t* out = A8i + row*lda8i;

        for (size_t col = 0; col < k; ++col) {
            double q = double2int_fp(row_ptr[col], sft);
            out[col] = mod_8i_256<ITER>(q);

            for (size_t j = 1; j < num_moduli; ++j) {
                auto val = table::readtab(j-1);
                int8_t* plane = A8i + j*incA8i;
                plane[row*lda8i + col] = mod_8i<ITER>(q, val);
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
        auto stats = compute_col_stats(k, B + col, ldb);
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftB[col] = -sft;

        for (size_t row = 0; row < k; ++row) {
            double q = double2int_fp(B[row*ldb + col], sft);
            B8i[col*ldb8i + row] = mod_8i_256<ITER>(q);

            for (size_t j = 1; j < num_moduli; ++j) {
                auto val = table::readtab(j-1);
                int8_t* plane = B8i + j*incB8i;
                plane[col*ldb8i + row] = mod_8i<ITER>(q, val);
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




// ---------------------------------------------------------

template <int ITER>
void fused_scaling_packA_task(
    size_t m_start, size_t m_end, size_t k,
    size_t num_moduli, const double* A, size_t lda,
    int8_t* pA_raw, int16_t* pSA_raw, float log2P
) {
    const size_t size_mk = (m_end - m_start) * k;

    for (size_t i = m_start; i < m_end; i += 16) {
        size_t cur_h = std::min((size_t)16, m_end - i);

        // 1. 计算这 16 行的 sft
        for (size_t ii = 0; ii < cur_h; ++ii) {
            size_t row = i + ii;
            auto stats = compute_row_stats(k, A + row * lda, lda);
            pSA_raw[row] = -compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        }

        // 2. 缩放并写入 SME 布局 (Tile 16xK)
        for (size_t m_idx = 0; m_idx < cur_h; ++m_idx) {
            size_t row = i + m_idx;
            int16_t sft = -pSA_raw[row];
            const double* src_row = A + row * lda;

            for (size_t col = 0; col < k; ++col) {
                double q = double2int_fp(src_row[col], sft);
                
                for (size_t j = 0; j < num_moduli; ++j) {
                    int8_t val;
                    if (j == 0) val = mod_8i_256<ITER>(q);
                    else val = mod_8i<ITER>(q, table::readtab(j - 1));

                    // SME 布局映射：[mod][M/16][K][16]
                    size_t plane_offset = j * (size_mk);
                    size_t pack_idx = ((i / 16) * k * 16) + (col * 16) + m_idx;
                    pA_raw[plane_offset + pack_idx] = val;
                }
            }
        }
    }
}

// B 的处理逻辑：按列打包，使用 64 字节 SVL 对齐
// 布局：[mod][N/64][K][64]
template <int ITER>
void fused_scaling_packB_task(
    size_t n_start, size_t n_end, size_t k,
    size_t num_moduli, const double* B, size_t ldb,
    int8_t* pB_raw, int16_t* pSB_raw, float log2P
) {
    const size_t n_total = n_end - n_start;
    const size_t num_n_tiles = (n_total + 63) / 64;  // 向上取整的 64 列块数
    const size_t size_nk = n_total * k;

    // B 是列主序或行主序？假设行主序，需要按列访问
    // 处理 N 维度，每次处理 64 列（SVL 对齐）
    for (size_t j = n_start; j < n_end; j += 64) {
        size_t cur_w = std::min((size_t)64, n_end - j);
        size_t tile_idx = (j - n_start) / 64;

        // 1. 计算这 64 列的 sft（对 B 的列计算统计量）
        // B 的列对应 K 维度中的向量，需要收集第 j..j+cur_w-1 列的数据
        for (size_t jj = 0; jj < cur_w; ++jj) {
            size_t col = j + jj;
            // 提取 B 的第 col 列（假设 B 是行主序，ldb 是行 stride）
            auto stats = compute_col_stats(k, B+col*ldb, col);
            pSB_raw[col] = -compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        }

        // 2. 缩放并写入 SME 布局 (Tile Kx64，转置后为 64xK)
        // 布局：[mod][N/64][K][64]
        for (size_t n_idx = 0; n_idx < cur_w; ++n_idx) {
            size_t col = j + n_idx;
            int16_t sft = -pSB_raw[col];

            for (size_t row = 0; row < k; ++row) {
                // B[row, col] 的元素
                double val_b = B[row * ldb + col];
                double q = double2int_fp(val_b, sft);

                for (size_t mod_idx = 0; mod_idx < num_moduli; ++mod_idx) {
                    int8_t val;
                    if (mod_idx == 0) val = mod_8i_256<ITER>(q);
                    else val = mod_8i<ITER>(q, table::readtab(mod_idx - 1));

                    // SME 布局：[mod][N/64][K][64]
                    // plane_offset: 当前模数平面的起始偏移
                    size_t plane_offset = mod_idx * (num_n_tiles * k * 64);
                    // tile_offset: 当前 64xK tile 内的偏移
                    // 在 tile 内布局为 [K][64]，即每行 64 个元素
                    size_t tile_offset = tile_idx * (k * 64);
                    // elem_offset: tile 内的具体位置 [row][n_idx]
                    size_t elem_offset = row * 64 + n_idx;
                    
                    pB_raw[plane_offset + tile_offset + elem_offset] = val;
                }
            }
        }
    }
}







} // namespace fast
} // namespace cpu
} // namespace oz2
