// // =============================================================================
// // cpu_scaling_accu_parallel.hpp — Part1 accu 模式 GCD 并行版
// // =============================================================================
// //
// // accu 模式的并行化比 fast 模式多一个约束：
// //
// // 【accu 执行顺序】
// //   Step1: extract_8i_launch   → 提取高7位，得到 A8i_high, B8i_high, sftA, sftB
// //   Step2: compute_C32i_matmul → A8i_high × B8i_high → C32i（标量三重循环）
// //   Step3: scaling_launch_cpu  → 读 C32i 调整 sft，再按行/列 scaling 写 A8i/B8i
// //
// // Step1 和 Step3 内部的行/列独立性与 fast 相同，可并行
// // Step2 是数据依赖前置：必须在 Step1 完成后、Step3 开始前串行执行
// // Step3 内部的 compute_sft_rowwise/colwise 读 C32i（只读），不同行/列独立
// //
// // 【并行方案】
// //   Step1 并行：
// //     Task A: extract_A8i_no_transpose（A 的全部行，行间无依赖）
// //     Task B: extract_B8i（B 的全部列，列间无依赖）
// //     → A 和 B 提取并发
// //
// //   Step2 串行（不可并行，矩阵乘有数据相关）
// //   → 后续可替换为 SME INT8 GEMM 加速（当前用标量）
// //
// //   Step3 并行（与 fast 相同的4路策略）：
// //     Task 0: scalingA 行 [0,   m/2)
// //     Task 1: scalingA 行 [m/2, m)
// //     Task 2: scalingB 列 [0,   n/2)
// //     Task 3: scalingB 列 [n/2, n)
// //
// // =============================================================================

// #pragma once

// #define SMALL_MAT_THRESHOLD 256

// #include <cstdint>
// #include <cstddef>
// #include <dispatch/dispatch.h>

// #include "../common/ozaki_traits.hpp"
// #include "../common/ozaki_math.hpp"
// #include "../common/table.hpp"
// #include "cpu_scaling_fast_parallel.hpp"   // 复用 scalingA_rows / scalingB_cols
// #include "cpu_scaling_accu.hpp"


// namespace oz2 {
// namespace cpu {
// namespace accu {

// // =============================================================================
// // 内部：extract_A8i 行范围版
// // =============================================================================
// static inline void extract_A8i_rows(
//     size_t row_begin, size_t row_end,
//     size_t k,
//     const double* A, size_t lda,
//     int8_t* A8i, size_t lda8i,
//     int16_t* sftA
// ) {
//     for (size_t row = row_begin; row < row_end; ++row) {
//         const double* row_ptr = A + row * lda;
//         auto stats = compute_row_stats(k, row_ptr, lda);
//         sftA[row] = 5 - Tilogb_double(stats.amax);

//         for (size_t col = 0; col < k; ++col)
//             A8i[row * lda8i + col] = double2int_8i(row_ptr[col], sftA[row]);
//     }
// }

// // =============================================================================
// // 内部：extract_B8i 列范围版
// // =============================================================================
// static inline void extract_B8i_cols(
//     size_t col_begin, size_t col_end,
//     size_t k,
//     const double* B, size_t ldb,
//     int8_t* B8i, size_t ldb8i,
//     int16_t* sftB
// ) {
//     for (size_t col = col_begin; col < col_end; ++col) {
//         auto stats = compute_col_stats(k, B + col, ldb);
//         sftB[col] = 5 - Tilogb_double(stats.amax);

//         for (size_t row_out = 0; row_out < k; ++row_out)
//             B8i[col * ldb8i + row_out] = double2int_8i(B[row_out * ldb + col], sftB[col]);
//     }
// }

// // =============================================================================
// // 内部：compute_sft_rowwise 行范围版（只读 C32i，写 sftA）
// // =============================================================================
// static inline void compute_sft_rowwise_range(
//     size_t row_begin, size_t row_end,
//     size_t m,
//     size_t n,
//     int32_t* C32i, size_t ldc32i,
//     int16_t* sft,
//     float log2P
// ) {
//     for (size_t row = row_begin; row < row_end; ++row) {
//        //int amax = oz2::find_max_rowwise(row_end - row_begin + row_begin, n, row, C32i, ldc32i);
//        int amax = oz2::find_max_rowwise(m, n, row, C32i, ldc32i);
//         int16_t sft_tmp = sft[row];
//         sft_tmp += float2int_rd(fmaf_rd(-CUDA_HALF_MAGIC, log2f(int2float_rn(amax)), log2P));
//         sft[row] = -sft_tmp;
//     }
// }

// // =============================================================================
// // 内部：compute_sft_colwise 列范围版（只读 C32i，写 sftB）
// // =============================================================================
// static inline void compute_sft_colwise_range(
//     size_t col_begin, size_t col_end,
//     size_t m,
//     int32_t* C32i, size_t ldc32i,
//     int16_t* sft,
//     float log2P
// ) {
//     for (size_t col = col_begin; col < col_end; ++col) {
//         int amax = oz2::find_max_colwise(m, C32i, col, ldc32i);
//         int16_t sft_tmp = sft[col];
//         sft_tmp += float2int_rd(fmaf_rd(-CUDA_HALF_MAGIC, log2f(int2float_rn(amax)), log2P));
//         sft[col] = -sft_tmp;
//     }
// }

// // =============================================================================
// // 公开接口：scaling_accu_fp64_parallel
// // 与原 scaling_accu_fp64 接口完全相同
// // =============================================================================
// inline void scaling_accu_fp64_parallel(
//     const CublasOperation op_A,
//     const CublasOperation op_B,
//     const size_t m, const size_t n, const size_t k,
//     const unsigned num_moduli,
//     const double* A, const size_t lda,
//     int8_t* A8i, int8_t* A8i_high,
//     const size_t lda8i, const size_t incA8i, int16_t* sftA,
//     const double* B, const size_t ldb,
//     int8_t* B8i, int8_t* B8i_high,
//     const size_t ldb8i, const size_t incB8i, int16_t* sftB,
//     int32_t* C32i, const size_t ldc32i,
//     const unsigned table_idx,
//     const bool skip_scalA, const bool skip_scalB
// ) {
//     dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
//     dispatch_group_t grp;

//     // ── Step 1: 并行提取高7位（A 和 B 同时） ─────────────────────
//     grp = dispatch_group_create();

//     if (!skip_scalA) {
//         dispatch_group_async(grp, q, ^{
//             if (op_A == CublasOperation::N) {
//                 extract_A8i_rows(0, m, k, A, lda, A8i_high, lda8i, sftA);
//             } else {
//                 // A 转置路径：按列提取（A 是 k×m）
//                 extract_B8i_cols(0, m, k, A, lda, A8i_high, lda8i, sftA);
//             }
//         });
//     }

//     if (!skip_scalB) {
//         dispatch_group_async(grp, q, ^{
//             if (op_B == CublasOperation::N) {
//                 // B 需转置：按列提取
//                 extract_B8i_cols(0, n, k, B, ldb, B8i_high, ldb8i, sftB);
//             } else {
//                 // B 不转置：按行提取
//                 extract_A8i_rows(0, n, k, B, ldb, B8i_high, ldb8i, sftB);
//             }
//         });
//     }

//     dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
//     dispatch_release(grp);

//     // ── Step 2: 串行矩阵乘（必须在 Step1 全部完成后） ─────────────
//     // C32i = A8i_high × B8i_high^T（用于后续调整 sft）
//     // 注意：这里是唯一不可并行的步骤
//     // 后续可替换为 SME GEMM 加速
//     {
//         for (size_t i = 0; i < m; ++i)
//             for (size_t j = 0; j < n; ++j)
//                 C32i[i * ldc32i + j] = 0;

//         for (size_t i = 0; i < m; ++i)
//             for (size_t j = 0; j < n; ++j) {
//                 int32_t sum = 0;
//                 for (size_t l = 0; l < k; ++l)
//                     sum += (int32_t)A8i_high[i * lda8i + l]
//                          * (int32_t)B8i_high[j * ldb8i + l];
//                 C32i[i * ldc32i + j] = sum;
//             }
//     }


//     // ── Step 3: 并行 scaling（4路，与 fast 相同） ─────────────────
//     const float log2P = table::accu::log2P[table_idx];
//     const size_t mA   = m / 2;
//     const size_t nB   = n / 2;

//     // Step 3a：并行调整 sft（读 C32i，写 sft）
//     grp = dispatch_group_create();

//     if (!skip_scalA) {
//         dispatch_group_async(grp, q, ^{
//             compute_sft_rowwise_range(0, mA, m,n, C32i, ldc32i, sftA, log2P);
//         });
//         dispatch_group_async(grp, q, ^{
//             compute_sft_rowwise_range(mA, m, m,n, C32i, ldc32i, sftA, log2P);
//         });
//     }
//     if (!skip_scalB) {
//         dispatch_group_async(grp, q, ^{
//             compute_sft_colwise_range(0, nB, m, C32i, ldc32i, sftB, log2P);
//         });
//         dispatch_group_async(grp, q, ^{
//             compute_sft_colwise_range(nB, n, m, C32i, ldc32i, sftB, log2P);
//         });
//     }

//     dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
//     dispatch_release(grp);

//     // Step 3b：并行 scaling 写出（sft 已就绪，行/列独立）
//     grp = dispatch_group_create();

//     auto do_scal = [&]<int ITER>() {
//         if (!skip_scalA && op_A == CublasOperation::N) {
//             dispatch_group_async(grp, q, ^{
//                 oz2::cpu::fast::scalingA_rows<ITER>(
//                     0, mA, k, num_moduli,
//                     A, lda, A8i, lda8i, incA8i, sftA, log2P);
//             });
//             dispatch_group_async(grp, q, ^{
//                 oz2::cpu::fast::scalingA_rows<ITER>(
//                     mA, m, k, num_moduli,
//                     A, lda, A8i, lda8i, incA8i, sftA, log2P);
//             });
//         }
//         if (!skip_scalB && op_B == CublasOperation::N) {
//             dispatch_group_async(grp, q, ^{
//                 oz2::cpu::fast::scalingB_cols<ITER>(
//                     0, nB, k, num_moduli,
//                     B, ldb, B8i, ldb8i, incB8i, sftB, log2P);
//             });
//             dispatch_group_async(grp, q, ^{
//                 oz2::cpu::fast::scalingB_cols<ITER>(
//                     nB, n, k, num_moduli,
//                     B, ldb, B8i, ldb8i, incB8i, sftB, log2P);
//             });
//         }
//     };

//     if      (num_moduli <= threshold<double>::iter1) do_scal.template operator()<1>();
//     else if (num_moduli <= threshold<double>::iter2) do_scal.template operator()<2>();
//     else if (num_moduli <= threshold<double>::iter3) do_scal.template operator()<3>();
//     else                                             do_scal.template operator()<4>();

//     dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
//     dispatch_release(grp);
// }

// } // namespace accu
// } // namespace cpu
// } // namespace oz2



// =============================================================================
// cpu_scaling_accu_parallel_FIXED.hpp — 修复后的 accu 模式 GCD 并行版
// =============================================================================
//
// 修复内容：
// 1. 添加 accu 专用的 scaling 函数，只使用已有 sft，不重新计算
// 2. 避免 Step3b 覆盖 Step3a 调整后的 sft 值
//
// =============================================================================

#pragma once

#define SMALL_MAT_THRESHOLD 256

#include <cstdint>
#include <cstddef>
#include <dispatch/dispatch.h>

#include "../common/ozaki_traits.hpp"
#include "../common/ozaki_math.hpp"
#include "../common/table.hpp"
#include "cpu_scaling_accu.hpp"
#include "../sme/sme_gemm_os2.hpp"


namespace oz2 {
namespace cpu {
namespace accu {

// =============================================================================
// 内部：extract_A8i 行范围版（与原版相同）
// =============================================================================
static inline void extract_A8i_rows(
    size_t row_begin, size_t row_end,
    size_t k,
    const double* A, size_t lda,
    int8_t* A8i, size_t lda8i,
    int16_t* sftA
) {
    for (size_t row = row_begin; row < row_end; ++row) {
        const double* row_ptr = A + row * lda;
        auto stats = compute_row_stats(k, row_ptr, lda);
        sftA[row] = 5 - Tilogb_double(stats.amax);

        for (size_t col = 0; col < k; ++col)
            A8i[row * lda8i + col] = double2int_8i(row_ptr[col], sftA[row]);
    }
}

// =============================================================================
// 内部：extract_B8i 列范围版（与原版相同）
// =============================================================================
static inline void extract_B8i_cols(
    size_t col_begin, size_t col_end,
    size_t k,
    const double* B, size_t ldb,
    int8_t* B8i, size_t ldb8i,
    int16_t* sftB
) {
    for (size_t col = col_begin; col < col_end; ++col) {
        auto stats = compute_col_stats(k, B + col, ldb);
        sftB[col] = 5 - Tilogb_double(stats.amax);

        for (size_t row_out = 0; row_out < k; ++row_out)
            B8i[col * ldb8i + row_out] = double2int_8i(B[row_out * ldb + col], sftB[col]);
    }
}

// =============================================================================
// 内部：compute_sft_rowwise 行范围版（与原版相同）
// =============================================================================
static inline void compute_sft_rowwise_range(
    size_t row_begin, size_t row_end,
    size_t m, size_t n,
    int32_t* C32i, size_t ldc32i,
    int16_t* sft,
    float log2P
) {
    for (size_t row = row_begin; row < row_end; ++row) {
        int amax = oz2::find_max_rowwise(m, n, row, C32i, ldc32i);
        int16_t sft_tmp = sft[row];
        sft_tmp += float2int_rd(fmaf_rd(-CUDA_HALF_MAGIC, log2f(int2float_rn(amax)), log2P));
        sft[row] = -sft_tmp;
    }
}

// =============================================================================
// 内部：compute_sft_colwise 列范围版（与原版相同）
// =============================================================================
static inline void compute_sft_colwise_range(
    size_t col_begin, size_t col_end,
    size_t m,
    int32_t* C32i, size_t ldc32i,
    int16_t* sft,
    float log2P
) {
    for (size_t col = col_begin; col < col_end; ++col) {
        int amax = oz2::find_max_colwise(m, C32i, col, ldc32i);
        int16_t sft_tmp = sft[col];
        sft_tmp += float2int_rd(fmaf_rd(-CUDA_HALF_MAGIC, log2f(int2float_rn(amax)), log2P));
        sft[col] = -sft_tmp;
    }
}

// =============================================================================
// 【修复】accu 专用：scalingA 行范围版（只使用已有 sft，不重新计算）
// =============================================================================
template <int ITER>
static inline void scalingA_rows_accu(
    size_t row_begin, size_t row_end,
    size_t k,
    size_t num_moduli,
    const double* A,
    size_t lda,
    int8_t* A8i,
    size_t lda8i,
    size_t incA8i,
    int16_t* sftA
) {
    for (size_t row = row_begin; row < row_end; ++row) {
        // 只读取 Step3a 调整后的 sft，不重新计算
        const int16_t sft = -sftA[row];
        const double* row_ptr = A + row * lda;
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
// 【修复】accu 专用：scalingB 列范围版（只使用已有 sft，不重新计算）
// =============================================================================
template <int ITER>
static inline void scalingB_cols_accu(
    size_t col_begin, size_t col_end,
    size_t k,
    size_t num_moduli,
    const double* B,
    size_t ldb,
    int8_t* B8i,
    size_t ldb8i,
    size_t incB8i,
    int16_t* sftB
) {
    for (size_t col = col_begin; col < col_end; ++col) {
        // 只读取 Step3a 调整后的 sft，不重新计算
        const int16_t sft = -sftB[col];
        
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
// 公开接口：scaling_accu_fp64_parallel（修复版）
// =============================================================================
inline void scaling_accu_fp64_parallel(
    const CublasOperation op_A,
    const CublasOperation op_B,
    const size_t m, const size_t n, const size_t k,
    const unsigned num_moduli,
    const double* A, const size_t lda,
    int8_t* A8i, int8_t* A8i_high,
    const size_t lda8i, const size_t incA8i, int16_t* sftA,
    const double* B, const size_t ldb,
    int8_t* B8i, int8_t* B8i_high,
    const size_t ldb8i, const size_t incB8i, int16_t* sftB,
    int32_t* C32i, const size_t ldc32i,
    const unsigned table_idx,
    const bool skip_scalA, const bool skip_scalB
) {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_group_t grp;

    // ── Step 1: 并行提取高7位（A 和 B 同时） ─────────────────────
    grp = dispatch_group_create();

    if (!skip_scalA) {
        dispatch_group_async(grp, q, ^{
            if (op_A == CublasOperation::N) {
                extract_A8i_rows(0, m, k, A, lda, A8i_high, lda8i, sftA);
            } else {
                extract_B8i_cols(0, m, k, A, lda, A8i_high, lda8i, sftA);
            }
        });
    }

    if (!skip_scalB) {
        dispatch_group_async(grp, q, ^{
            if (op_B == CublasOperation::N) {
                extract_B8i_cols(0, n, k, B, ldb, B8i_high, ldb8i, sftB);
            } else {
                extract_A8i_rows(0, n, k, B, ldb, B8i_high, ldb8i, sftB);
            }
        });
    }

    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    dispatch_release(grp);

    // // ── Step 2: 串行矩阵乘 ─────────────────────────────────────────
    // {
    //     for (size_t i = 0; i < m; ++i)
    //         for (size_t j = 0; j < n; ++j)
    //             C32i[i * ldc32i + j] = 0;

    //     for (size_t i = 0; i < m; ++i)
    //         for (size_t j = 0; j < n; ++j) {
    //             int32_t sum = 0;
    //             for (size_t l = 0; l < k; ++l)
    //                 sum += (int32_t)A8i_high[i * lda8i + l]
    //                      * (int32_t)B8i_high[j * ldb8i + l];
    //             C32i[i * ldc32i + j] = sum;
    //         }
    // }

    //  ── Step 2: sme矩阵乘 ─────────────────────────────────────────
    {
    // 准备临时缓冲区用于 SME Packing
    // 注意：accu 模式下只需要做一次单模数的 GEMM
    std::vector<int8_t> packA(m * k);
    std::vector<int8_t> packB(k * n);
    
    // 调用你之前实现的 SME 16x64 内核
    // 假设 A8i_high 和 B8i_high 是 Row-major 存储
    sme::gemm_int8_experimental(
        m, n, k, 
        A8i_high, B8i_high, 
        C32i, 
        packA.data(), packB.data(), 
        sme::SmeKernelVersion::V3_16x64
    );
    }

    // ── Step 3: 并行 scaling ───────────────────────────────────────
    const float log2P = table::accu::log2P[table_idx];
    const size_t mA   = m / 2;
    const size_t nB   = n / 2;

    // Step 3a：并行调整 sft（读 C32i，写 sft）
    grp = dispatch_group_create();

    if (!skip_scalA) {
        dispatch_group_async(grp, q, ^{
            compute_sft_rowwise_range(0, mA, m, n, C32i, ldc32i, sftA, log2P);
        });
        dispatch_group_async(grp, q, ^{
            compute_sft_rowwise_range(mA, m, m, n, C32i, ldc32i, sftA, log2P);
        });
    }
    if (!skip_scalB) {
        dispatch_group_async(grp, q, ^{
            compute_sft_colwise_range(0, nB, m, C32i, ldc32i, sftB, log2P);
        });
        dispatch_group_async(grp, q, ^{
            compute_sft_colwise_range(nB, n, m, C32i, ldc32i, sftB, log2P);
        });
    }

    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    dispatch_release(grp);

    // Step 3b：【修复】使用 accu 专用函数，只读取 sft 不重新计算
    grp = dispatch_group_create();

    auto do_scal = [&]<int ITER>() {
        if (!skip_scalA) {
            if (op_A == CublasOperation::N) {
                dispatch_group_async(grp, q, ^{
                    // 使用 accu 专用函数
                    scalingA_rows_accu<ITER>(
                        0, mA, k, num_moduli,
                        A, lda, A8i, lda8i, incA8i, sftA);
                });
                dispatch_group_async(grp, q, ^{
                    // 使用 accu 专用函数
                    scalingA_rows_accu<ITER>(
                        mA, m, k, num_moduli,
                        A, lda, A8i, lda8i, incA8i, sftA);
                });
            } else {
                // A 转置路径
                dispatch_group_async(grp, q, ^{
                    scalingB_cols_accu<ITER>(
                        0, m, k, num_moduli,
                        A, lda, A8i, lda8i, incA8i, sftA);
                });
            }
        }
        
        if (!skip_scalB) {
            if (op_B == CublasOperation::N) {
                dispatch_group_async(grp, q, ^{
                    // 使用 accu 专用函数
                    scalingB_cols_accu<ITER>(
                        0, nB, k, num_moduli,
                        B, ldb, B8i, ldb8i, incB8i, sftB);
                });
                dispatch_group_async(grp, q, ^{
                    // 使用 accu 专用函数
                    scalingB_cols_accu<ITER>(
                        nB, n, k, num_moduli,
                        B, ldb, B8i, ldb8i, incB8i, sftB);
                });
            } else {
                // B 不转置路径
                dispatch_group_async(grp, q, ^{
                    scalingA_rows_accu<ITER>(
                        0, n, k, num_moduli,
                        B, ldb, B8i, ldb8i, incB8i, sftB);
                });
            }
        }
    };

    if      (num_moduli <= threshold<double>::iter1) do_scal.template operator()<1>();
    else if (num_moduli <= threshold<double>::iter2) do_scal.template operator()<2>();
    else if (num_moduli <= threshold<double>::iter3) do_scal.template operator()<3>();
    else                                             do_scal.template operator()<4>();

    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    dispatch_release(grp);
}

} // namespace accu
} // namespace cpu
} // namespace oz2
