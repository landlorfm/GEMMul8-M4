// // =============================================================================
// // cpu_gemm_os2_sme.cpp — OS II 主实现（SME 集成版）
// // =============================================================================
// //
// // 与原始版本的差异：
// //   Part2 的三重 for 循环替换为 sme::gemm_int8_os2()
// //   新增打包缓冲区（在函数开头分配，所有模数复用）
// //   其余 Part1 / Part3+4 逻辑完全不变
// //
// // 编译：
// //   clang++ -std=c++17 -O3 -march=armv9-a+sme \
// //       cpu_gemm_os2_sme.cpp sme_gemm_v2.s -framework Accelerate -o ...
// //
// // =============================================================================

// #include <vector>
// #include <cstdint>
// #include <cassert>
// #include <cstring>
// #include <chrono>   // 可选：内部计时
// #include <cstdio>   // 可选：调试打印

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
// #include "../sme/sme_gemm_os2.hpp"  

// namespace oz2 {
// namespace cpu {

// // =============================================================================
// // gemm_os2_fp64 — SME 集成版
// // 接口与原始版本完全相同，调用方无需修改
// // =============================================================================
// void gemm_os2_fp64(
//     size_t m, size_t n, size_t k,
//     const double* A, size_t lda,
//     const double* B, size_t ldb,
//     double* C, size_t ldc,
//     unsigned num_moduli,
//     double alpha,
//     double beta,
//     bool fastmode
// ) {
//     assert(num_moduli >= 2);

//     // -------------------------------------------------------------------------
//     // layout parameters（与原始版本完全相同）
//     // -------------------------------------------------------------------------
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

//     bool P_is_double = (num_moduli <= 7);

//     // -------------------------------------------------------------------------
//     // 缓冲区（与原始版本相同，新增两个打包缓冲区）
//     // -------------------------------------------------------------------------
//     std::vector<int16_t> sftA(m), sftB(n);

//     std::vector<int8_t> A8i(num_A8i * sizeA8i);
//     std::vector<int8_t> B8i(num_B8i * sizeB8i);

//     std::vector<int32_t> C32i(sizeC8i);
//     std::vector<int8_t>  C8i(num_moduli * sizeC8i);

//     // ── 新增：SME 打包缓冲区（所有模数复用，避免循环内 malloc）──
//     // 大小与 A8i[0] 和 B8i[0] 相同（打包不改变元素数量）
//     std::vector<int8_t> pack_A_buf(sizeA8i);
//     std::vector<int8_t> pack_B_buf(sizeB8i);

//     // -------------------------------------------------------------------------
//     // Part 1: scaling（与原始版本完全相同）
//     // -------------------------------------------------------------------------
//     const unsigned table_idx = num_moduli - 2;

//     if (fastmode) {
//         oz2::cpu::fast::scaling_fast_fp64(
//             CublasOperation::N,
//             CublasOperation::N,
//             m, n, k,
//             num_moduli,
//             A, lda,
//             A8i.data(), lda8i, sizeA8i,
//             sftA.data(),
//             B, ldb,
//             B8i.data(), ldb8i, sizeB8i,
//             sftB.data(),
//             table_idx,
//             false,
//             false
//         );
//     } else {
//         int8_t* A8i_high = enable_skip_scalA ? A8i.data() + offsetA : nullptr;
//         int8_t* B8i_high = enable_skip_scalB ? B8i.data() + offsetB : nullptr;

//         oz2::cpu::accu::scaling_accu_fp64(
//             CublasOperation::N,
//             CublasOperation::N,
//             m, n, k,
//             num_moduli,
//             A, lda,
//             A8i.data(), A8i_high, lda8i, sizeA8i,
//             sftA.data(),
//             B, ldb,
//             B8i.data(), B8i_high, ldb8i, sizeB8i,
//             sftB.data(),
//             C32i.data(), ldc32i,
//             table_idx,
//             false,
//             false
//         );
//     }

//     // -------------------------------------------------------------------------
//     // Part 2: per-modulus GEMM（SME 替换版）
//     // -------------------------------------------------------------------------
//     //
//     // 原始版本：三重 for 循环，~36ms
//     // SME 版本：pack + sme_int8_gemm_v2，预期 <1ms（14个模数合计）
//     //
//     // 布局说明：
//     //   A8i[s]: [m × k]  行主序（row = A 的行，col = K 维度）
//     //   B8i[s]: [n × k]  行主序（row = B 的行/filter，col = K 维度）
//     //   C[i,j] = Σ_k A[i,k] * B[j,k]（等价于 A × B^T）
//     //   sme_int8_gemm 的 pack_B_os2 直接处理 [n×k] 格式，无需额外转置

//     for (size_t i = 0; i < num_moduli; ++i) {
//         const int8_t* Ai = A8i.data() + i * sizeA8i;
//         const int8_t* Bi = B8i.data() + i * sizeB8i;
//         int8_t*       Ci = C8i.data() + i * sizeC8i;

//         // 清零 C32i（SME kernel 会覆盖，但 scalar 回退需要清零）
//         std::fill(C32i.begin(), C32i.end(), int32_t(0));

//         // ── SME GEMM（自动回退到标量）────────────────────────────
//         oz2::cpu::sme::gemm_int8_os2(
//             m, n, k,
//             Ai,              // A8i[s]: [m × k]
//             Bi,              // B8i[s]: [n × k]
//             C32i.data(),     // 输出: [m × n] int32
//             pack_A_buf.data(),
//             pack_B_buf.data()
//         );

//         // C8i = mod(C32i, p[i])（与原始版本完全相同）
//         conv32i_2_8i_cpu(
//             i,
//             sizeC8i,
//             C32i.data(),
//             Ci
//         );
//     }

//     // -------------------------------------------------------------------------
//     // Part 3+4: inverse scaling + CRT（与原始版本完全相同）
//     // -------------------------------------------------------------------------
//     inverse_scaling_fp64(
//         P_is_double,
//         num_moduli,
//         m, n,
//         C8i.data(),
//         ldc8i,
//         sizeC8i,
//         C, ldc,
//         sftA.data(), sftB.data(),
//         alpha, beta
//     );
// }

// } // namespace cpu
// } // namespace oz2



// =============================================================================
// cpu_gemm_os2_sme.cpp — OS II 主实现（SME 集成版）
// =============================================================================
//
// 与原始版本的差异：
//   Part2 的三重 for 循环替换为 sme::gemm_int8_os2()
//   新增打包缓冲区（在函数开头分配，所有模数复用）
//   其余 Part1 / Part3+4 逻辑完全不变
//
// 编译：
//   clang++ -std=c++17 -O3 -march=armv9-a+sme \
//       cpu_gemm_os2_sme.cpp sme_gemm_v2.s -framework Accelerate -o ...
//
// =============================================================================

#include <vector>
#include <cstdint>
#include <cassert>
#include <cstring>
#include <chrono>   // 可选：内部计时
#include <cstdio>   // 可选：调试打印

#ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
#else
    #include <cblas.h>
#endif

#include "../common/table.hpp"
#include "../common/ozaki_traits.hpp"

#include "cpu_scaling_fast.hpp"
#include "cpu_scaling_accu.hpp"
#include "cpu_conv32i_2_8i.hpp"
#include "cpu_inverse_scaling.hpp"
#include "../sme/sme_gemm_os2.hpp"  

namespace oz2 {
namespace cpu {

// =============================================================================
// gemm_os2_fp64 — SME 集成版
// 接口与原始版本完全相同，调用方无需修改
// =============================================================================
void gemm_os2_fp64(
    size_t m, size_t n, size_t k,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double* C, size_t ldc,
    unsigned num_moduli,
    double alpha,
    double beta,
    bool fastmode
) {
    assert(num_moduli >= 2);

    // -------------------------------------------------------------------------
    // layout parameters（与原始版本完全相同）
    // -------------------------------------------------------------------------
    const size_t lda8i  = k;
    const size_t ldb8i  = k;
    const size_t ldc32i = n;
    const size_t ldc8i  = n;

    const size_t sizeA8i = lda8i * m;
    const size_t sizeB8i = ldb8i * n;
    const size_t sizeC8i = ldc32i * m;

    const size_t offsetA = sizeA8i * num_moduli;
    const size_t offsetB = sizeB8i * num_moduli;

    const bool enable_skip_scalA = !fastmode;
    const bool enable_skip_scalB = !fastmode;

    const unsigned num_A8i = num_moduli + (enable_skip_scalA ? 1 : 0);
    const unsigned num_B8i = num_moduli + (enable_skip_scalB ? 1 : 0);

    bool P_is_double = (num_moduli <= 7);

    // -------------------------------------------------------------------------
    // 缓冲区（与原始版本相同，新增两个打包缓冲区）
    // -------------------------------------------------------------------------
    std::vector<int16_t> sftA(m), sftB(n);

    std::vector<int8_t> A8i(num_A8i * sizeA8i);
    std::vector<int8_t> B8i(num_B8i * sizeB8i);

    std::vector<int32_t> C32i(sizeC8i);
    std::vector<int8_t>  C8i(num_moduli * sizeC8i);

    // ── 新增：SME 打包缓冲区（所有模数复用，避免循环内 malloc）──
    // 大小与 A8i[0] 和 B8i[0] 相同（打包不改变元素数量）
    std::vector<int8_t> pack_A_buf(sizeA8i);
    std::vector<int8_t> pack_B_buf(sizeB8i);

    // -------------------------------------------------------------------------
    // Part 1: scaling（与原始版本完全相同）
    // -------------------------------------------------------------------------
    const unsigned table_idx = num_moduli - 2;

    if (fastmode) {
        oz2::cpu::fast::scaling_fast_fp64(
            CublasOperation::N,
            CublasOperation::N,
            m, n, k,
            num_moduli,
            A, lda,
            A8i.data(), lda8i, sizeA8i,
            sftA.data(),
            B, ldb,
            B8i.data(), ldb8i, sizeB8i,
            sftB.data(),
            table_idx,
            false,
            false
        );
    } else {
        int8_t* A8i_high = enable_skip_scalA ? A8i.data() + offsetA : nullptr;
        int8_t* B8i_high = enable_skip_scalB ? B8i.data() + offsetB : nullptr;

        oz2::cpu::accu::scaling_accu_fp64(
            CublasOperation::N,
            CublasOperation::N,
            m, n, k,
            num_moduli,
            A, lda,
            A8i.data(), A8i_high, lda8i, sizeA8i,
            sftA.data(),
            B, ldb,
            B8i.data(), B8i_high, ldb8i, sizeB8i,
            sftB.data(),
            C32i.data(), ldc32i,
            table_idx,
            false,
            false
        );
    }


    // -------------------------------------------------------------------------
    // Part 2: per-modulus GEMM（SME 替换版）
    // -------------------------------------------------------------------------
    //
    // 原始版本：三重 for 循环，~36ms
    // SME 版本：pack + sme_int8_gemm_v2，预期 <1ms（14个模数合计）
    //
    // 布局说明：
    //   A8i[s]: [m × k]  行主序（row = A 的行，col = K 维度）
    //   B8i[s]: [n × k]  行主序（row = B 的行/filter，col = K 维度）
    //   C[i,j] = Σ_k A[i,k] * B[j,k]（等价于 A × B^T）
    //   sme_int8_gemm 的 pack_B_os2 直接处理 [n×k] 格式，无需额外转置

    for (size_t i = 0; i < num_moduli; ++i) {
        const int8_t* Ai = A8i.data() + i * sizeA8i;
        const int8_t* Bi = B8i.data() + i * sizeB8i;
        int8_t*       Ci = C8i.data() + i * sizeC8i;

        // 清零 C32i（SME kernel 会覆盖，但 scalar 回退需要清零）
        std::fill(C32i.begin(), C32i.end(), int32_t(0));

        // ── SME GEMM（自动回退到标量）────────────────────────────
        oz2::cpu::sme::gemm_int8_os2(
            m, n, k,
            Ai,              // A8i[s]: [m × k]
            Bi,              // B8i[s]: [n × k]
            C32i.data(),     // 输出: [m × n] int32
            pack_A_buf.data(),
            pack_B_buf.data()
        );

        // C8i = mod(C32i, p[i])（与原始版本完全相同）
        conv32i_2_8i_cpu(
            i,
            sizeC8i,
            C32i.data(),
            Ci
        );
    }


    // -------------------------------------------------------------------------
    // Part 3+4: inverse scaling + CRT（与原始版本完全相同）
    // -------------------------------------------------------------------------
    inverse_scaling_fp64(
        P_is_double,
        num_moduli,
        m, n,
        C8i.data(),
        ldc8i,
        sizeC8i,
        C, ldc,
        sftA.data(), sftB.data(),
        alpha, beta
    );
}

} // namespace cpu
} // namespace oz2