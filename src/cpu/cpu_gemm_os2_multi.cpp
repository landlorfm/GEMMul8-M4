// // =============================================================================
// // cpu_gemm_os2_multi.cpp — OS II 三后端完整实现
// // =============================================================================
// //
// // 提供三种 Part2 后端，通过 GemmBackend 枚举选择：
// //   SCALAR   — 原始三重循环（参考基准）
// //   CBLAS    — cblas_sgemm FP32 模拟 INT8（AMX 加速）
// //   SME      — sme_int8_gemm_v2 纯 INT8（SME 加速）
// //
// // 所有后端的 Part1 / Part3+4 完全相同，只有 Part2 不同。
// // 正确性：三者结果应完全一致（FP32 可精确表示 INT8 范围内的整数）。
// //
// // 编译：
// //   clang++ -std=c++17 -O3 -march=armv9-a+sme \
// //       cpu_gemm_os2_multi.cpp sme_gemm_v3.s \
// //       -framework Accelerate -I. -I../common -o gemm_os2_multi
// //
// // =============================================================================

// #pragma once
// #include <vector>
// #include <cstdint>
// #include <cassert>
// #include <cstring>
// #include <stdexcept>

// #ifdef __APPLE__
//     #include <Accelerate/Accelerate.h>
// #else
//     #include <cblas.h>
// #endif

// #include "../common/table.hpp"
// #include "../common/ozaki_traits.hpp"
// #include "cpu_scaling_fast.hpp"
// #include "cpu_scaling_accu.hpp"
// #include "cpu_conv32i_2_8i.hpp"
// #include "cpu_inverse_scaling.hpp"
// #include "../sme/sme_gemm_os2.hpp"   // gemm_int8_os2, pack_B_os2_fast 等

// namespace oz2 {
// namespace cpu {

// // =============================================================================
// // 后端选择枚举
// // =============================================================================
// // enum class GemmBackend {
// //     SCALAR,   // 原始三重循环
// //     CBLAS,    // cblas_sgemm FP32（AMX）
// //     SME,      // sme_int8_gemm_v2（SME INT8）
// //     SME_PREPACK_B,  // SME + B 预打包（B 固定时使用）
// // };

// // =============================================================================
// // cblas FP32 后端实现
// //
// // 语义：C[m×n] = A[m×k] × B^T[k×n]，其中 B 存储为 [n×k]
// // INT8 值在 FP32 中精确表示，结果 int32 转换无精度损失
// //
// // 注意：cblas_sgemm 输出是 float，需要转换回 int32
// // =============================================================================
// static void part2_cblas(
//     size_t m, size_t n, size_t k,
//     size_t num_moduli,
//     const std::vector<int8_t>& A8i,   // [num_moduli][m × k]
//     const std::vector<int8_t>& B8i,   // [num_moduli][n × k]
//     std::vector<int32_t>& C32i,       // [m × n] 工作缓冲
//     std::vector<int8_t>& C8i,         // [num_moduli][m × n] 输出
//     // 复用缓冲（调用方提供，避免每次 malloc）
//     std::vector<float>& Afp,          // [m × k]
//     std::vector<float>& Bfp,          // [n × k]
//     std::vector<float>& Cfp           // [m × n]
// ) {
//     const size_t sizeA = m * k;
//     const size_t sizeB = n * k;
//     const size_t sizeC = m * n;

//     for (size_t i = 0; i < num_moduli; ++i) {
//         const int8_t* Ai = A8i.data() + i * sizeA;
//         const int8_t* Bi = B8i.data() + i * sizeB;
//         int8_t*       Ci = C8i.data() + i * sizeC;

//         // INT8 → FP32 转换
//         for (size_t j = 0; j < sizeA; ++j) Afp[j] = (float)Ai[j];
//         for (size_t j = 0; j < sizeB; ++j) Bfp[j] = (float)Bi[j];

//         // cblas_sgemm: C = A × B^T
//         // A[m×k] NoTrans, B[n×k] Trans → C[m×n]
//         cblas_sgemm(
//             CblasRowMajor,
//             CblasNoTrans,   // A: m×k
//             CblasTrans,     // B: n×k，转置后为 k×n
//             (int)m, (int)n, (int)k,
//             1.0f,
//             Afp.data(), (int)k,
//             Bfp.data(), (int)k,
//             0.0f,
//             Cfp.data(), (int)n
//         );

//         // FP32 → INT32（精确，无精度损失）
//         for (size_t j = 0; j < sizeC; ++j)
//             C32i[j] = (int32_t)Cfp[j];

//         // mod 运算
//         conv32i_2_8i_cpu(i, sizeC, C32i.data(), Ci);
//     }
// }

// // =============================================================================
// // 标量后端实现
// // =============================================================================
// static void part2_scalar(
//     size_t m, size_t n, size_t k,
//     size_t num_moduli,
//     const std::vector<int8_t>& A8i,
//     const std::vector<int8_t>& B8i,
//     std::vector<int32_t>& C32i,
//     std::vector<int8_t>& C8i
// ) {
//     const size_t sizeA = m * k;
//     const size_t sizeB = n * k;
//     const size_t sizeC = m * n;

//     for (size_t i = 0; i < num_moduli; ++i) {
//         const int8_t* Ai = A8i.data() + i * sizeA;
//         const int8_t* Bi = B8i.data() + i * sizeB;
//         int8_t*       Ci = C8i.data() + i * sizeC;

//         std::fill(C32i.begin(), C32i.end(), int32_t(0));

//         for (size_t row = 0; row < m; ++row) {
//             const int8_t* A_row = Ai + row * k;
//             int32_t*      C_row = C32i.data() + row * n;
//             for (size_t col = 0; col < n; ++col) {
//                 const int8_t* B_row = Bi + col * k;
//                 int32_t acc = 0;
//                 #pragma clang loop vectorize(enable)
//                 for (size_t t = 0; t < k; ++t)
//                     acc += (int32_t)A_row[t] * (int32_t)B_row[t];
//                 C_row[col] = acc;
//             }
//         }
//         conv32i_2_8i_cpu(i, sizeC, C32i.data(), Ci);
//     }
// }

// // =============================================================================
// // SME 后端实现
// // =============================================================================
// static void part2_sme(
//     size_t m, size_t n, size_t k,
//     size_t num_moduli,
//     const std::vector<int8_t>& A8i,
//     const std::vector<int8_t>& B8i,
//     std::vector<int32_t>& C32i,
//     std::vector<int8_t>& C8i,
//     std::vector<int8_t>& pack_A_buf,
//     std::vector<int8_t>& pack_B_buf
// ) {
//     const size_t sizeA = m * k;
//     const size_t sizeB = n * k;
//     const size_t sizeC = m * n;

//     for (size_t i = 0; i < num_moduli; ++i) {
//         const int8_t* Ai = A8i.data() + i * sizeA;
//         const int8_t* Bi = B8i.data() + i * sizeB;
//         int8_t*       Ci = C8i.data() + i * sizeC;

//         // 统一入口：内部自动选择 SME 或标量回退
//         oz2::cpu::sme::gemm_int8_os2(
//             m, n, k, Ai, Bi, C32i.data(),
//             pack_A_buf.data(), pack_B_buf.data()
//         );

//         conv32i_2_8i_cpu(i, sizeC, C32i.data(), Ci);
//     }
// }

// // SME + B 预打包（B 固定场景）
// static void part2_sme_prepack(
//     size_t m, size_t n, size_t k,
//     size_t num_moduli,
//     const std::vector<int8_t>& A8i,
//     const std::vector<int8_t>& all_B_packed,  // 已预打包
//     std::vector<int32_t>& C32i,
//     std::vector<int8_t>& C8i,
//     std::vector<int8_t>& pack_A_buf
// ) {
//     const size_t sizeA = m * k;
//     const size_t sizeB = n * k;
//     const size_t sizeC = m * n;

//     for (size_t i = 0; i < num_moduli; ++i) {
//         const int8_t* Ai       = A8i.data()       + i * sizeA;
//         const int8_t* Bi_pack  = all_B_packed.data() + i * sizeB;
//         int8_t*       Ci       = C8i.data()        + i * sizeC;

//         oz2::cpu::sme::gemm_int8_os2_prepack(
//             m, n, k, Ai, Bi_pack, C32i.data(), pack_A_buf.data()
//         );

//         conv32i_2_8i_cpu(i, sizeC, C32i.data(), Ci);
//     }
// }

// // =============================================================================
// // 顶层接口：gemm_os2_fp64_multi
// // 与原 gemm_os2_fp64 接口完全相同，增加 backend 参数
// // =============================================================================
// void gemm_os2_fp64_multi(
//     size_t m, size_t n, size_t k,
//     const double* A, size_t lda,
//     const double* B, size_t ldb,
//     double* C, size_t ldc,
//     unsigned num_moduli,
//     double alpha,
//     double beta,
//     bool fastmode,
//     GemmBackend backend = GemmBackend::SME,
//     // B 预打包缓存（SME_PREPACK_B 模式下由调用方管理生命周期）
//     // nullptr 表示不使用预打包
//     std::vector<int8_t>* cached_B_packed = nullptr,
//     bool* B_cache_valid = nullptr
// ) {
//     assert(num_moduli >= 2);

//     // ── layout parameters（不变）────────────────────────────────
//     const size_t lda8i  = k;
//     const size_t ldb8i  = k;
//     const size_t ldc32i = n;
//     const size_t ldc8i  = n;
//     const size_t sizeA8i = lda8i * m;
//     const size_t sizeB8i = ldb8i * n;
//     const size_t sizeC8i = ldc32i * m;
//     const size_t offsetA = sizeA8i * num_moduli;
//     const size_t offsetB = sizeB8i * num_moduli;

//     const bool enable_skip_scalA = !fastmode;
//     const bool enable_skip_scalB = !fastmode;
//     const unsigned num_A8i = num_moduli + (enable_skip_scalA ? 1 : 0);
//     const unsigned num_B8i = num_moduli + (enable_skip_scalB ? 1 : 0);
//     const bool P_is_double = (num_moduli <= 7);

//     // ── 缓冲区分配 ───────────────────────────────────────────────
//     std::vector<int16_t> sftA(m), sftB(n);
//     std::vector<int8_t>  A8i(num_A8i * sizeA8i);
//     std::vector<int8_t>  B8i(num_B8i * sizeB8i);
//     std::vector<int32_t> C32i(sizeC8i);
//     std::vector<int8_t>  C8i(num_moduli * sizeC8i);

//     // 后端专用缓冲（按需分配）
//     std::vector<int8_t>  pack_A_buf, pack_B_buf;
//     std::vector<float>   Afp, Bfp, Cfp;

//     if (backend == GemmBackend::SME || backend == GemmBackend::SME_PREPACK_B) {
//         pack_A_buf.resize(sizeA8i);
//         pack_B_buf.resize(sizeB8i);
//     }
//     if (backend == GemmBackend::CBLAS) {
//         Afp.resize(sizeA8i);
//         Bfp.resize(sizeB8i);
//         Cfp.resize(sizeC8i);
//     }

//     // ── Part 1: scaling（所有后端相同）──────────────────────────
//     const unsigned table_idx = num_moduli - 2;

//     if (fastmode) {
//         oz2::cpu::fast::scaling_fast_fp64(
//             CublasOperation::N, CublasOperation::N,
//             m, n, k, num_moduli,
//             A, lda, A8i.data(), lda8i, sizeA8i, sftA.data(),
//             B, ldb, B8i.data(), ldb8i, sizeB8i, sftB.data(),
//             table_idx, false, false
//         );
//     } else {
//         int8_t* A8i_high = enable_skip_scalA ? A8i.data() + offsetA : nullptr;
//         int8_t* B8i_high = enable_skip_scalB ? B8i.data() + offsetB : nullptr;
//         oz2::cpu::accu::scaling_accu_fp64(
//             CublasOperation::N, CublasOperation::N,
//             m, n, k, num_moduli,
//             A, lda, A8i.data(), A8i_high, lda8i, sizeA8i, sftA.data(),
//             B, ldb, B8i.data(), B8i_high, ldb8i, sizeB8i, sftB.data(),
//             C32i.data(), ldc32i, table_idx, false, false
//         );
//     }

//     // ── Part 2: GEMM（按后端分发）───────────────────────────────
//     switch (backend) {

//     case GemmBackend::SCALAR:
//         part2_scalar(m, n, k, num_moduli, A8i, B8i, C32i, C8i);
//         break;

//     case GemmBackend::CBLAS:
//         part2_cblas(m, n, k, num_moduli, A8i, B8i,
//                     C32i, C8i, Afp, Bfp, Cfp);
//         break;

//     case GemmBackend::SME:
//         part2_sme(m, n, k, num_moduli, A8i, B8i,
//                   C32i, C8i, pack_A_buf, pack_B_buf);
//         break;

//     case GemmBackend::SME_PREPACK_B: {
//         // B 预打包：若缓存无效则先打包
//         if (cached_B_packed && B_cache_valid) {
//             if (!(*B_cache_valid)) {
//                 cached_B_packed->resize(num_moduli * sizeB8i);
//                 oz2::cpu::sme::prepare_B_packed(
//                     num_moduli, n, k,
//                     B8i.data(),
//                     cached_B_packed->data()
//                 );
//                 *B_cache_valid = true;
//             }
//             part2_sme_prepack(m, n, k, num_moduli,
//                               A8i, *cached_B_packed,
//                               C32i, C8i, pack_A_buf);
//         } else {
//             // 没有缓存则退化为普通 SME
//             part2_sme(m, n, k, num_moduli, A8i, B8i,
//                       C32i, C8i, pack_A_buf, pack_B_buf);
//         }
//         break;
//     }
//     }

//     // ── Part 3+4: inverse scaling（所有后端相同）────────────────
//     inverse_scaling_fp64(
//         P_is_double, num_moduli, m, n,
//         C8i.data(), ldc8i, sizeC8i,
//         C, ldc,
//         sftA.data(), sftB.data(),
//         alpha, beta
//     );
// }

// } // namespace cpu
// } // namespace oz2


