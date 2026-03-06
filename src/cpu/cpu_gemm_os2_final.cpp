// =============================================================================
// cpu_gemm_os2_final.cpp — OS II 完整最终实现
// =============================================================================
//
// Part1: GCD 4路并行 scaling（fast + accu 两种模式）
// Part2: 三后端可切换（SCALAR / CBLAS_FP32 / SME_INT8）
// Part3+4: 不变
//
// 编译：
//   clang++ -std=c++17 -O3 -march=armv9-a+sme \
//       cpu_gemm_os2_final.cpp sme_gemm_v3.s \
//       -framework Accelerate -I. -I../common -o gemm_os2_final
//
// =============================================================================

#include <vector>
#include <cstdint>
#include <cassert>
#include <cstring>

#ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
#else
    #include <cblas.h>
#endif

#include "../common/table.hpp"
#include "../common/ozaki_traits.hpp"
#include "cpu_scaling_fast.hpp"
#include "cpu_scaling_fast_parallel.hpp"    // Part1 fast 并行版
#include "cpu_scaling_accu.hpp"
#include "cpu_scaling_accu_parallel.hpp"    // Part1 accu 并行版
#include "cpu_conv32i_2_8i.hpp"
#include "cpu_inverse_scaling.hpp"
#include "../sme/sme_gemm_os2.hpp"       // SME INT8 GEMM
#include "cpu_gemm_os2_final.hpp"

namespace oz2 {
namespace cpu {

// // =============================================================================
// // 后端枚举
// // =============================================================================
// enum class GemmBackend {
//     SCALAR,
//     CBLAS,
//     SME,
//     SME_PREPACK_B,
// };

// =============================================================================
// gemm_os2_fp64_final
// =============================================================================
void gemm_os2_fp64_final(
    size_t m, size_t n, size_t k,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double* C, size_t ldc,
    unsigned num_moduli,
    double alpha, double beta,
    bool fastmode,
    bool parallel_part1,          // 是否启用 Part1 并行
    GemmBackend backend,
    // B 预打包缓存（SME_PREPACK_B 用）
    std::vector<int8_t>* cached_B_packed,
    bool* B_cache_valid 
) {
    assert(num_moduli >= 2);

    const size_t lda8i  = k, ldb8i = k, ldc32i = n, ldc8i = n;
    const size_t sizeA8i = m * k, sizeB8i = n * k, sizeC8i = m * n;
    const size_t offsetA = sizeA8i * num_moduli;
    const size_t offsetB = sizeB8i * num_moduli;

    const bool enable_skip_scalA = !fastmode;
    const bool enable_skip_scalB = !fastmode;
    const unsigned num_A8i = num_moduli + (enable_skip_scalA ? 1 : 0);
    const unsigned num_B8i = num_moduli + (enable_skip_scalB ? 1 : 0);
    const bool P_is_double = (num_moduli <= 7);
    const unsigned table_idx = num_moduli - 2;

    std::vector<int16_t> sftA(m), sftB(n);
    std::vector<int8_t>  A8i(num_A8i * sizeA8i);
    std::vector<int8_t>  B8i(num_B8i * sizeB8i);
    std::vector<int32_t> C32i(sizeC8i);
    std::vector<int8_t>  C8i(num_moduli * sizeC8i);
    std::vector<int8_t>  pack_A_buf, pack_B_buf;
    std::vector<float>   Afp, Bfp, Cfp;

    if (backend == GemmBackend::SME || backend == GemmBackend::SME_PREPACK_B) {
        pack_A_buf.resize(sizeA8i);
        pack_B_buf.resize(sizeB8i);
    }
    if (backend == GemmBackend::CBLAS) {
        Afp.resize(sizeA8i); Bfp.resize(sizeB8i); Cfp.resize(sizeC8i);
    }

    // ── Part 1: scaling ───────────────────────────────────────────
    if (fastmode) {
        if (parallel_part1) {
            oz2::cpu::fast::scaling_fast_fp64_parallel(
                CublasOperation::N, CublasOperation::N,
                m, n, k, num_moduli,
                A, lda, A8i.data(), lda8i, sizeA8i, sftA.data(),
                B, ldb, B8i.data(), ldb8i, sizeB8i, sftB.data(),
                table_idx, false, false
            );
        } else {
            oz2::cpu::fast::scaling_fast_fp64(
                CublasOperation::N, CublasOperation::N,
                m, n, k, num_moduli,
                A, lda, A8i.data(), lda8i, sizeA8i, sftA.data(),
                B, ldb, B8i.data(), ldb8i, sizeB8i, sftB.data(),
                table_idx, false, false
            );
        }
    } else {
        int8_t* A8i_high = A8i.data() + offsetA;
        int8_t* B8i_high = B8i.data() + offsetB;
        if (parallel_part1) {
            oz2::cpu::accu::scaling_accu_fp64_parallel(
                CublasOperation::N, CublasOperation::N,
                m, n, k, num_moduli,
                A, lda, A8i.data(), A8i_high, lda8i, sizeA8i, sftA.data(),
                B, ldb, B8i.data(), B8i_high, ldb8i, sizeB8i, sftB.data(),
                C32i.data(), ldc32i, table_idx, false, false
            );
        } else {
            oz2::cpu::accu::scaling_accu_fp64(
                CublasOperation::N, CublasOperation::N,
                m, n, k, num_moduli,
                A, lda, A8i.data(), A8i_high, lda8i, sizeA8i, sftA.data(),
                B, ldb, B8i.data(), B8i_high, ldb8i, sizeB8i, sftB.data(),
                C32i.data(), ldc32i, table_idx, false, false
            );
        }
    }

    // ── Part 2: GEMM ──────────────────────────────────────────────
    for (size_t i = 0; i < num_moduli; ++i) {
        const int8_t* Ai = A8i.data() + i * sizeA8i;
        const int8_t* Bi = B8i.data() + i * sizeB8i;
        int8_t*       Ci = C8i.data() + i * sizeC8i;

        std::fill(C32i.begin(), C32i.end(), int32_t(0));

        switch (backend) {
        case GemmBackend::SCALAR:
            for (size_t r = 0; r < m; ++r) {
                const int8_t* ar = Ai + r * k;
                int32_t*      cr = C32i.data() + r * n;
                for (size_t c = 0; c < n; ++c) {
                    const int8_t* br = Bi + c * k;
                    int32_t acc = 0;
                    for (size_t t = 0; t < k; ++t) acc += (int32_t)ar[t] * (int32_t)br[t];
                    cr[c] = acc;
                }
            }
            break;

        case GemmBackend::CBLAS:
            for (size_t j = 0; j < sizeA8i; ++j) Afp[j] = (float)Ai[j];
            for (size_t j = 0; j < sizeB8i; ++j) Bfp[j] = (float)Bi[j];
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)m, (int)n, (int)k, 1.0f,
                        Afp.data(), (int)k, Bfp.data(), (int)k,
                        0.0f, Cfp.data(), (int)n);
            for (size_t j = 0; j < sizeC8i; ++j) C32i[j] = (int32_t)Cfp[j];
            break;

        case GemmBackend::SME:
            oz2::cpu::sme::gemm_int8_os2(
                m, n, k, Ai, Bi, C32i.data(),
                pack_A_buf.data(), pack_B_buf.data());
            break;

        case GemmBackend::SME_PREPACK_B:
            if (cached_B_packed && B_cache_valid) {
                if (!(*B_cache_valid)) {
                    cached_B_packed->resize(num_moduli * sizeB8i);
                    oz2::cpu::sme::prepare_B_packed(
                        num_moduli, n, k,
                        B8i.data(), cached_B_packed->data());
                    *B_cache_valid = true;
                }
                oz2::cpu::sme::gemm_int8_os2_prepack(
                    m, n, k, Ai,
                    cached_B_packed->data() + i * sizeB8i,
                    C32i.data(), pack_A_buf.data());
            } else {
                oz2::cpu::sme::gemm_int8_os2(
                    m, n, k, Ai, Bi, C32i.data(),
                    pack_A_buf.data(), pack_B_buf.data());
            }
            break;
        }

        conv32i_2_8i_cpu(i, sizeC8i, C32i.data(), Ci);
    }

    // ── Part 3+4: inverse scaling ─────────────────────────────────
    inverse_scaling_fp64(
        P_is_double, num_moduli, m, n,
        C8i.data(), ldc8i, sizeC8i,
        C, ldc, sftA.data(), sftB.data(), alpha, beta
    );
}

} // namespace cpu
} // namespace oz2