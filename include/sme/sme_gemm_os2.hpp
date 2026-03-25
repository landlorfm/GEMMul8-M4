#pragma once
#include <cstdint>
#include <cstring>
#include <cassert>
#include <vector>
#include <algorithm>

// =============================================================================
// 汇编内核声明 (由 .s 文件提供)
// =============================================================================
extern "C" {
    void sme_int8_gemm_16x16(const int8_t* A, const int8_t* B, int32_t* C, int M, int K, int N);
    void sme_int8_gemm_16x32(const int8_t* A, const int8_t* B, int32_t* C, int M, int K, int N);
    void sme_int8_gemm_16x64(const int8_t* A, const int8_t* B, int32_t* C, int M, int K, int N);
   // void _sme_int8_gemm_16x128(const int8_t* A, const int8_t* B, int32_t* C, int M, int K, int N);
}

namespace oz2 {
namespace cpu {
namespace sme {

// 论文实验版本枚举
enum class SmeKernelVersion {
    V1_16x16 = 16,
    V2_16x32 = 32,
    V3_16x64 = 64,  // 推荐默认版
   // V4_16x128 = 128
};

// =============================================================================
// 通用打包逻辑 (支持动态 Tile Width)
// =============================================================================

// // A 矩阵打包保持不变：[M/16][K/4][16][4]
// inline void pack_A_fast(int M, int K, const int8_t* __restrict__ src, int8_t* __restrict__ dst) {
//     const int num_m_tiles = M / 16;
//     const int num_k_grps  = K / 4;
//     for (int i = 0; i < num_m_tiles; ++i) {
//         for (int ii = 0; ii < 16; ++ii) {
//             const int8_t* s = src + (size_t)(i * 16 + ii) * K;
//             int8_t* d = dst + (size_t)i * K * 16 + ii * 4;
//             for (int kg = 0; kg < num_k_grps; ++kg) {
//                 // 每个 kg 块间隔 16*4=64 字节
//                 memcpy(d + (size_t)kg * 64, s + kg * 4, 4);
//             }
//         }
//     }
// }

inline void pack_A_fast(int M, int K, const int8_t* __restrict__ src, int8_t* __restrict__ dst) {
    const int num_m_tiles = M / 16;
    const int num_k_grps  = K / 4;
    for (int i = 0; i < num_m_tiles; ++i) {
        for (int ii = 0; ii < 16; ++ii) {
            const int32_t* s32 = reinterpret_cast<const int32_t*>(src + (size_t)(i * 16 + ii) * K);
            int32_t* d32 = reinterpret_cast<int32_t*>(dst + (size_t)i * K * 16 + ii * 4);
            for (int kg = 0; kg < num_k_grps; ++kg) {
                // 直接赋值，不使用 memcpy
                d32[kg * 16] = s32[kg]; 
            }
        }
    }
}



// B 矩阵打包：根据 tile_n 动态调整布局
// 布局：[N/tile_n][tile_n/16][K/4][16][4]
inline void pack_B_variant(int N, int K, int tile_n, const int8_t* __restrict__ src, int8_t* __restrict__ dst) {
    const int num_k_grps = K / 4;
    const int sub_tiles = tile_n / 16;
    for (int j_outer = 0; j_outer < N / tile_n; ++j_outer) {
        int8_t* dst_outer = dst + (size_t)j_outer * K * tile_n;
        for (int sub = 0; sub < sub_tiles; ++sub) {
            int8_t* dst_tile = dst_outer + (size_t)sub * K * 16;
            int col_base = j_outer * tile_n + sub * 16;
            for (int jj = 0; jj < 16; ++jj) {
                const int8_t* src_row = src + (size_t)(col_base + jj) * K;
                for (int kg = 0; kg < num_k_grps; ++kg) {
                    memcpy(dst_tile + (size_t)kg * 64 + jj * 4, src_row + kg * 4, 4);
                }
            }
        }
    }
}

// =============================================================================
// 标量回退 (带 Stride 处理尾部)
// =============================================================================
inline void scalar_gemm_with_stride(size_t m, size_t n_tail, size_t k,
                                   const int8_t* A, const int8_t* B_tail, int32_t* C_tail,
                                   size_t ldc_total) {
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n_tail; ++j) {
            int32_t acc = 0;
            for (size_t t = 0; t < k; ++t) {
                acc += (int32_t)A[i * k + t] * (int32_t)B_tail[j * k + t];
            }
            C_tail[i * ldc_total + j] = acc;
        }
    }
}

// =============================================================================
// 核心实验分发函数
// =============================================================================
inline void gemm_int8_experimental(size_t m, size_t n, size_t k,
                                  const int8_t* A, const int8_t* B, int32_t* C,
                                  int8_t* pA, int8_t* pB,
                                  SmeKernelVersion version = SmeKernelVersion::V3_16x64) {
    int tile_n = static_cast<int>(version);
    size_t n_sme = (n / tile_n) * tile_n;

    if (m % 16 == 0 && k % 4 == 0 && n_sme > 0) {
        pack_A_fast((int)m, (int)k, A, pA);
        pack_B_variant((int)n_sme, (int)k, tile_n, B, pB);

        switch (version) {
            case SmeKernelVersion::V1_16x16:  sme_int8_gemm_16x16(pA, pB, C, (int)m, (int)k, (int)n_sme); break;
            case SmeKernelVersion::V2_16x32:  sme_int8_gemm_16x32(pA, pB, C, (int)m, (int)k, (int)n_sme); break;
            case SmeKernelVersion::V3_16x64:  sme_int8_gemm_16x64(pA, pB, C, (int)m, (int)k, (int)n_sme); break;
           // case SmeKernelVersion::V4_16x128: sme_int8_gemm_16x128(pA, pB, C, (int)m, (int)k, (int)n_sme); break;
        }

        if (n_sme < n) {
            scalar_gemm_with_stride(m, n - n_sme, k, A, B + n_sme * k, C + n_sme, n);
        }
    } else {
        scalar_gemm_with_stride(m, n, k, A, B, C, n);
    }
}

// =============================================================================
// 保持原名的标准接口（预留供项目主体调用）
// =============================================================================
inline void gemm_int8_os2(
    size_t m, size_t n, size_t k,
    const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
    int8_t* __restrict__ pack_A_buf, int8_t* __restrict__ pack_B_buf
) {
    // 默认使用性能最优的 16x64 版本
    gemm_int8_experimental(m, n, k, A, B, C, pack_A_buf, pack_B_buf, SmeKernelVersion::V3_16x64);
}


// =============================================================================
// B 预打包优化接口（实验对比增强版）
// =============================================================================

/**
 * @brief 预打包 B 矩阵，支持多版本 Tile 布局
 * @param num_moduli Ozaki Scheme 中的模数数量 (L)
 * @param n 矩阵列数
 * @param k 矩阵内积维度
 * @param B8i_all 原始 B 矩阵数组 [num_moduli][n][k]
 * @param all_B_packed 打包后的目标缓存
 * @param version 目标核函数版本（决定打包步进）
 */
inline void prepare_B_packed_experimental(
    size_t num_moduli,
    size_t n, size_t k,
    const int8_t* __restrict__ B8i_all,
    int8_t* __restrict__       all_B_packed,
    SmeKernelVersion version = SmeKernelVersion::V3_16x64
) {
    int tile_n = static_cast<int>(version);
    
    // 只有在 N 能够被当前 Tile 宽度整除时才进行 SME 打包优化
    // 否则，后续 gemm_prepack 逻辑会检测并自动回退到标量
    if (n % tile_n != 0 || k % 4 != 0) return;
    
    const size_t sizeB = n * k;
    for (size_t i = 0; i < num_moduli; ++i) {
        pack_B_variant(
            (int)n, (int)k, tile_n,
            B8i_all     + i * sizeB,
            all_B_packed + i * sizeB
        );
    }
}

/**
 * @brief 使用预打包数据的 GEMM 调用（实验版）
 */
inline void gemm_int8_os2_prepack_experimental(
    size_t m, size_t n, size_t k,
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B_packed, // 已根据对应 version 打包好的数据
    int32_t* __restrict__      C,
    int8_t* __restrict__      pack_A_buf,
    SmeKernelVersion version = SmeKernelVersion::V3_16x64
) {
    int tile_n = static_cast<int>(version);

    if (m % 16 == 0 && k % 4 == 0 && n % tile_n == 0) {
        // 1. A 还是需要在线打包（因为 A 随输入变化）
        pack_A_fast((int)m, (int)k, A, pack_A_buf);

        // 2. 根据版本调用对应汇编内核
        switch (version) {
            case SmeKernelVersion::V1_16x16:  sme_int8_gemm_16x16(pack_A_buf, B_packed, C, (int)m, (int)k, (int)n); break;
            case SmeKernelVersion::V2_16x32:  sme_int8_gemm_16x32(pack_A_buf, B_packed, C, (int)m, (int)k, (int)n); break;
            case SmeKernelVersion::V3_16x64:  sme_int8_gemm_16x64(pack_A_buf, B_packed, C, (int)m, (int)k, (int)n); break;
        }
    } else {
        // 回退逻辑：注意这里的 B_packed 布局可能不符合标量要求，
        // 建议在预打包阶段如果发现不对齐，就不要调用此 prepack 接口，或者 B 维持两份拷贝
        scalar_gemm_with_stride(m, n, k, A, B_packed, C, n);
    }
}

// =============================================================================
// 向后兼容接口（供 GEMMul8-M4 主程序使用）
// =============================================================================

inline void prepare_B_packed(
    size_t num_moduli,
    size_t n, size_t k,
    const int8_t* __restrict__ B8i_all,
    int8_t* __restrict__       all_B_packed
) {
    // 默认使用最优的 V3 (16x64) 布局
    prepare_B_packed_experimental(num_moduli, n, k, B8i_all, all_B_packed, SmeKernelVersion::V3_16x64);
}

inline void gemm_int8_os2_prepack(
    size_t m, size_t n, size_t k,
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B_packed,
    int32_t* __restrict__      C,
    int8_t* __restrict__      pack_A_buf
) {
    gemm_int8_os2_prepack_experimental(m, n, k, A, B_packed, C, pack_A_buf, SmeKernelVersion::V3_16x64);
}






// ----------------------------------------------------
void gemm_int8_packed_input(
    size_t m, size_t n, size_t k,
    const int8_t* Ai_packed, // 已经是 [M/16][K][16]
    const int8_t* Bi_packed, // 已经是 [N/64][K][64]
    int32_t* C32i,
    SmeKernelVersion version
) {
    // 根据 M4 的 SVL (Streaming Vector Length) 调用汇编
    // 这里不再调用原先的 sme::gemm_int8_os2，因为那个函数内部有自有的 packing
    
    // 直接循环调用 micro-kernel
    for (size_t i = 0; i < m; i += 16) {
        for (size_t j = 0; j < n; j += 64) {
            // 调用汇编：sme_gemm_v3_16x64_kernel
            // 此处直接传入已经偏移好的 Ai_packed 和 Bi_packed
            sme_int8_gemm_16x64(Ai_packed, Bi_packed, C32i, m, k, n);
        }
    }
}




} // namespace sme
} // namespace cpu
} // namespace oz2