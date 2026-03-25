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

#include "../../include/common/table.hpp"
#include "../../include/common/ozaki_traits.hpp"
#include "../../include/cpu/cpu_scaling_fast.hpp"
#include "../../include/cpu/cpu_scaling_fast_parallel.hpp"    // Part1 fast 并行版
#include "../../include/cpu/cpu_scaling_accu.hpp"
#include "../../include/cpu/cpu_scaling_accu_parallel.hpp"    // Part1 accu 并行版
#include "../../include/cpu/cpu_conv32i_2_8i.hpp"
#include "../../include/cpu/cpu_inverse_scaling.hpp"
#include "../../include/sme/sme_gemm_os2.hpp"       // SME INT8 GEMM
#include "../../include/cpu/cpu_gemm_os2_final.hpp"
#include "../../include/neon/gemm_neon_int8.hpp"


namespace oz2 {
namespace cpu {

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
    // std::vector<int32_t> C32i(sizeC8i+256);
    std::vector<int8_t>  C8i(num_moduli * sizeC8i);
    std::vector<int8_t>  pack_A_buf, pack_B_buf;
    std::vector<float>   Afp, Bfp, Cfp;

    if (backend == GemmBackend::SME || backend == GemmBackend::SME_PREPACK_B) {
        pack_A_buf.resize(sizeA8i);
        pack_B_buf.resize(sizeB8i);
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


    // ── Part 2: GEMM (parallel over residues) ─────────────────────

#pragma omp parallel
{
    // ===== Thread-local buffers =====
    std::vector<int32_t> C32i_local(sizeC8i);

    std::vector<int8_t> pack_A_local;
    std::vector<int8_t> pack_B_local;

    if (backend == GemmBackend::SME || backend == GemmBackend::SME_PREPACK_B) {
        pack_A_local.resize(sizeA8i);
        pack_B_local.resize(sizeB8i);
    }

#pragma omp for schedule(static)
    for (int i = 0; i < (int)num_moduli; ++i) {

        const int8_t* Ai = A8i.data() + i * sizeA8i;
        const int8_t* Bi = B8i.data() + i * sizeB8i;
        int8_t*       Ci = C8i.data() + i * sizeC8i;

        std::fill(C32i_local.begin(), C32i_local.end(), int32_t(0));

        switch (backend) {

        case GemmBackend::SCALAR:
        {
            for (size_t r = 0; r < m; ++r) {
                const int8_t* ar = Ai + r * k;
                int32_t* cr = C32i_local.data() + r * n;

                for (size_t c = 0; c < n; ++c) {
                    const int8_t* br = Bi + c * k;
                    int32_t acc = 0;
                    
                    #pragma clang loop vectorize(enable) interleave(enable)
                    for (size_t t = 0; t < k; ++t)
                        acc += (int32_t)ar[t] * (int32_t)br[t];

                    cr[c] = acc;
                }
            }
            break;
        }

        case GemmBackend::NEON:
        {
            gemm_int8_neon(m, n, k, Ai, Bi, C32i_local.data());
            break;
        }

        case GemmBackend::SME:
        {
            oz2::cpu::sme::gemm_int8_os2(
                m, n, k,
                Ai,
                Bi,
                C32i_local.data(),
                pack_A_local.data(),
                pack_B_local.data()
            );
            break;
        }

        case GemmBackend::SME_PREPACK_B:
        {
            if (cached_B_packed && B_cache_valid) {

                if (!(*B_cache_valid)) {
#pragma omp critical
                    {
                        if (!(*B_cache_valid)) {
                            cached_B_packed->resize(num_moduli * sizeB8i);

                            oz2::cpu::sme::prepare_B_packed(
                                num_moduli,
                                n,
                                k,
                                B8i.data(),
                                cached_B_packed->data()
                            );

                            *B_cache_valid = true;
                        }
                    }
                }

                oz2::cpu::sme::gemm_int8_os2_prepack(
                    m,
                    n,
                    k,
                    Ai,
                    cached_B_packed->data() + i * sizeB8i,
                    C32i_local.data(),
                    pack_A_local.data()
                );
            }
            else {
                oz2::cpu::sme::gemm_int8_os2(
                    m,
                    n,
                    k,
                    Ai,
                    Bi,
                    C32i_local.data(),
                    pack_A_local.data(),
                    pack_B_local.data()
                );
            }

            break;
        }

        }

        conv32i_2_8i_cpu(i, sizeC8i, C32i_local.data(), Ci);
    }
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






// #include <vector>
// #include <cstdint>
// #include <cassert>
// #include <cstring>
// #include <memory>
// #include <dispatch/dispatch.h>

// #ifdef __APPLE__
//     #include <Accelerate/Accelerate.h>
// #else
//     #include <cblas.h>
// #endif

// #include "../../include/common/table.hpp"
// #include "../../include/common/ozaki_traits.hpp"
// #include "../../include/cpu/cpu_scaling_fast_parallel.hpp"
// #include "../../include/cpu/cpu_scaling_accu_parallel.hpp"
// #include "../../include/cpu/cpu_conv32i_2_8i.hpp"
// #include "../../include/cpu/cpu_inverse_scaling.hpp"
// #include "../../include/sme/sme_gemm_os2.hpp"
// #include "../../include/cpu/cpu_gemm_os2_final.hpp"
// #include "../../include/neon/gemm_neon_int8.hpp"

// namespace oz2 {
// namespace cpu {

// // M4 优化参数
// #define M_TILE 128
// #define ALIGN 64

// // 辅助工具：对齐分配内存
// template <typename T>
// static T* aligned_alloc_ptr(size_t size) {
//     void* ptr = nullptr;
//     if (posix_memalign(&ptr, ALIGN, size * sizeof(T)) != 0) return nullptr;
//     return static_cast<T*>(ptr);
// }

// struct AlignedDeleter {
//     void operator()(void* p) const { free(p); }
// };

// template <typename T>
// using unique_aligned_ptr = std::unique_ptr<T[], AlignedDeleter>;

// // =============================================================================
// // gemm_os2_fp64_final - 重构融合版
// // =============================================================================
// void gemm_os2_fp64_final(
//     size_t m, size_t n, size_t k,
//     const double* A, size_t lda,
//     const double* B, size_t ldb,
//     double* C, size_t ldc,
//     unsigned num_moduli,
//     double alpha, double beta,
//     bool fastmode,
//     bool parallel_part1,
//     GemmBackend backend,
//     std::vector<int8_t>* cached_B_packed,
//     bool* B_cache_valid 
// ) {
//     assert(num_moduli >= 2);

//     const size_t size_mn = m * n;
//     const size_t size_mk = m * k;
//     const size_t size_kn = k * n;
//     const unsigned table_idx = num_moduli - 2;
//     const bool P_is_double = (num_moduli <= 7);

//     // ── 内存预分配 (零 Vector 分配) ──
//     unique_aligned_ptr<int16_t> sftA(aligned_alloc_ptr<int16_t>(m));
//     unique_aligned_ptr<int16_t> sftB(aligned_alloc_ptr<int16_t>(n));
//     unique_aligned_ptr<int8_t>  A_packed(aligned_alloc_ptr<int8_t>(num_moduli * size_mk));
//     unique_aligned_ptr<int8_t>  B_packed(aligned_alloc_ptr<int8_t>(num_moduli * size_kn));
//     unique_aligned_ptr<int8_t>  C8i(aligned_alloc_ptr<int8_t>(num_moduli * size_mn));
    
//     // 临时的 A8i_high / B8i_high 仅在 Accu 模式下分配
//     unique_aligned_ptr<int8_t> A8i_high, B8i_high, C32i_accu;
//     if (!fastmode) {
//         A8i_high.reset(aligned_alloc_ptr<int8_t>(size_mk));
//         B8i_high.reset(aligned_alloc_ptr<int8_t>(size_kn));
//         //C32i_accu.reset(aligned_alloc_ptr<int32_t>(size_mn));
//         C32i_accu = unique_aligned_ptr<int8_t>(aligned_alloc_ptr<int8_t>(size_mn));
//     }

//     dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);


//     int8_t* pA_raw = A_packed.get();
//     int8_t* pB_raw = B_packed.get();
//     int8_t* pC8i_raw = C8i.get();
//     int16_t* pSA_raw = sftA.get();
//     int16_t* pSB_raw = sftB.get();

//     // ── Part 1: Scaling & Packing Fusion ──────────────────────────
//     if (fastmode) {
//         float log2P = table::fast::log2P[table_idx];
//         // 融合处理：直接从 FP64 A/B 到 SME-Packed 格式
//         // 这里根据 backend 决定是否执行针对 SME 的重排
//         if (backend == GemmBackend::SME || backend == GemmBackend::SME_PREPACK_B) {
//             // A 处理：分块并行
//             dispatch_apply(m / M_TILE + (m % M_TILE != 0), queue, ^(size_t idx) {
//                 size_t m_start = idx * M_TILE;
//                 size_t m_end = std::min(m, m_start + M_TILE);
//                 // 内部融合 Scaling -> SME Packing
//                 fast::fused_scaling_packA_task<2>(
//                     m_start, m_end, k, num_moduli, A, lda, 
//                    pA_raw, pSA_raw, log2P
//                 );
//             });

//             // B 处理：类似 fusion
//             fast::fused_scaling_packB_task<2>(
//                 0, n, k, num_moduli, B, ldb, 
//                 B_packed.get(), sftB.get(), log2P
//             );
//         } else {
//             // 非 SME 后端使用原有的并行 Scaling (写入 Planar 布局)
//             fast::scaling_fast_fp64_parallel(
//                 CublasOperation::N, CublasOperation::N, m, n, k, num_moduli,
//                 A, lda, A_packed.get(), k, size_mk, sftA.get(),
//                 B, ldb, B_packed.get(), k, size_kn, sftB.get(),
//                 table_idx, false, false
//             );
//         }
//     } else {
//         // Accu 模式：执行 Step1/2/3 流程
//         accu::scaling_accu_fp64_parallel(
//             CublasOperation::N, CublasOperation::N, m, n, k, num_moduli,
//             A, lda, A_packed.get(), A8i_high.get(), k, size_mk, sftA.get(),
//             B, ldb, B_packed.get(), B8i_high.get(), k, size_kn, sftB.get(),
//             reinterpret_cast<int32_t*>(C32i_accu.get()), n, table_idx, false, false
//         );
//     }

//     // ── Part 2: GEMM (Parallel over Residues) ─────────────────────
//     // 使用 GCD 替换 OMP 以获得更好的 M4 调度性能
//     dispatch_group_t gemm_group = dispatch_group_create();

//     for (unsigned i = 0; i < num_moduli; ++i) {
//         dispatch_group_async(gemm_group, queue, ^{
//             // 线程局部结果缓冲区（对齐以供 SME 使用）
//             unique_aligned_ptr<int32_t> C32i_local(aligned_alloc_ptr<int32_t>(size_mn));
//             std::memset(C32i_local.get(), 0, size_mn * sizeof(int32_t));

//             // const int8_t* Ai = A_packed.get() + i * size_mk;
//             // const int8_t* Bi = B_packed.get() + i * size_kn;

//             // 使用原始指针进行偏移计算
//             const int8_t* Ai = pA_raw + i * size_mk;
//             const int8_t* Bi = pB_raw + i * size_kn;

//             switch (backend) {
//                 case GemmBackend::SME:
//                 case GemmBackend::SME_PREPACK_B:
//                     // 调用已 Pack 好的 SME 内核，不再在内部进行重排
//                     sme::gemm_int8_packed_input(m, n, k, Ai, Bi, C32i_local.get(), 
//                                                sme::SmeKernelVersion::V3_16x64);
//                     break;
//                 case GemmBackend::NEON:
//                     gemm_int8_neon(m, n, k, Ai, Bi, C32i_local.get());
//                     break;
//                 default:
//                     // Scalar fallback
//                     for (size_t r = 0; r < m; ++r) {
//                         for (size_t c = 0; c < n; ++c) {
//                             int32_t acc = 0;
//                             for (size_t t = 0; t < k; ++t)
//                                 acc += (int32_t)Ai[r * k + t] * (int32_t)Bi[c * k + t];
//                             C32i_local.get()[r * n + c] = acc;
//                         }
//                     }
//                     break;
//             }

//             // 直接融合转换
//             //conv32i_2_8i_cpu(i, size_mn, C32i_local.get(), C8i.get() + i * size_mn);
//             conv32i_2_8i_cpu(i, size_mn, C32i_local.get(), pC8i_raw + i * size_mn);
//         });
//     }
//     dispatch_group_wait(gemm_group, DISPATCH_TIME_FOREVER);
//     dispatch_release(gemm_group);

//     // ── Part 3+4: Inverse Scaling ─────────────────────────────────
//     inverse_scaling_fp64(
//         P_is_double, num_moduli, m, n,
//         C8i.get(), n, size_mn,
//         C, ldc, sftA.get(), sftB.get(), alpha, beta
//     );
// }

// } // namespace cpu
// } // namespace oz2