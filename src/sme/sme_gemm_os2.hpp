// // =============================================================================
// // sme_gemm_os2.hpp — SME INT8 GEMM 集成头文件，用于 OS II Part2
// // =============================================================================
// //
// // 使用方式：在 gemm_os2_fp64 的 Part2 循环中替换三重 for 循环
// //
// // 接口约定（与 OS II 布局对齐）：
// //   A8i[s]: [m × k]  行主序  int8
// //   B8i[s]: [n × k]  行主序  int8  （注意：是 n×k，不是 k×n）
// //   C32i:   [m × n]  行主序  int32 输出
// //
// //   计算语义：C[i,j] = Σ_k A[i,k] * B[j,k]  （即 A × B^T）
// //
// // pack_B 说明：
// //   OS II 的 B8i 是 [n × k]，可以直接理解为 B_T[n × k]
// //   SME kernel 需要 pack_B 格式 [N/16][K/4][16][4]
// //   pack_B_os2 函数直接从 [n × k] 打包，无需额外转置
// //
// // =============================================================================

// #pragma once
// #include <cstdint>
// #include <cstring>
// #include <cassert>
// #include <vector>

// // 汇编内核声明
// extern "C" void sme_int8_gemm(
//     const int8_t*  A_packed,
//     const int8_t*  B_packed,
//     int32_t*       C,
//     int            M,
//     int            K,
//     int            N
// );

// namespace oz2 {
// namespace cpu {
// namespace sme {

// // =============================================================================
// // 维度对齐检查
// // pack_A / pack_B 要求 M、N 是16的倍数，K 是4的倍数
// // 不满足时回退到标量实现
// // =============================================================================
// inline bool sme_compatible(size_t m, size_t n, size_t k) {
//     return (m % 16 == 0) && (n % 16 == 0) && (k % 4 == 0)
//         && (m > 0) && (n > 0) && (k > 0);
// }

// // =============================================================================
// // pack_A: [M][K] 行主序 → [M/16][K/4][16][4]
// //
// // smopa 语义要求 z0.b[i*4+e] = A[i_base+i][k_base+e]
// // 即每64字节 = 16行 × 4列的交织排列
// // =============================================================================
// inline void pack_A(
//     int M, int K,
//     const int8_t* __restrict__ src,
//     int8_t* __restrict__ dst
// ) {
//     const int num_m_tiles = M / 16;
//     const int num_k_grps  = K / 4;
//     int idx = 0;
//     for (int i_tile = 0; i_tile < num_m_tiles; ++i_tile) {
//         for (int k_grp = 0; k_grp < num_k_grps; ++k_grp) {
//             for (int ii = 0; ii < 16; ++ii) {
//                 const int row = i_tile * 16 + ii;
//                 const int col = k_grp * 4;
//                 dst[idx++] = src[row * K + col + 0];
//                 dst[idx++] = src[row * K + col + 1];
//                 dst[idx++] = src[row * K + col + 2];
//                 dst[idx++] = src[row * K + col + 3];
//             }
//         }
//     }
// }

// // =============================================================================
// // pack_B_os2: B8i[n × k] 行主序 → [N/16][K/4][16][4]
// //
// // OS II 中 B8i 已经是 [n × k]（每行是一个 filter），
// // 语义上等价于 B_T[n × k]，即 B_T[j][k] = B8i[j][k]
// // 因此直接按 B_T 打包，不需要额外转置
// //
// // 与 pack_A 完全对称：将 B8i[j_tile*16+jj][k_grp*4+e] 打包进 z1
// // =============================================================================
// inline void pack_B_os2(
//     int N, int K,
//     const int8_t* __restrict__ src,   // B8i: [N][K] 行主序
//     int8_t* __restrict__ dst
// ) {
//     const int num_n_tiles = N / 16;
//     const int num_k_grps  = K / 4;
//     int idx = 0;
//     for (int j_tile = 0; j_tile < num_n_tiles; ++j_tile) {
//         for (int k_grp = 0; k_grp < num_k_grps; ++k_grp) {
//             for (int jj = 0; jj < 16; ++jj) {
//                 const int row = j_tile * 16 + jj;
//                 const int col = k_grp * 4;
//                 dst[idx++] = src[row * K + col + 0];
//                 dst[idx++] = src[row * K + col + 1];
//                 dst[idx++] = src[row * K + col + 2];
//                 dst[idx++] = src[row * K + col + 3];
//             }
//         }
//     }
// }

// // =============================================================================
// // 标量回退实现（维度不满足对齐时使用）
// // 与 OS II 原始 Part2 完全等价
// // =============================================================================
// inline void scalar_gemm_os2(
//     size_t m, size_t n, size_t k,
//     const int8_t* __restrict__ A,   // [m × k]
//     const int8_t* __restrict__ B,   // [n × k]（B_T 视角）
//     int32_t* __restrict__ C         // [m × n]
// ) {
//     std::fill(C, C + m * n, int32_t(0));
//     for (size_t row = 0; row < m; ++row) {
//         const int8_t* A_row = A + row * k;
//         int32_t*      C_row = C + row * n;
//         for (size_t col = 0; col < n; ++col) {
//             const int8_t* B_row = B + col * k;
//             int32_t acc = 0;
//             #pragma clang loop vectorize(enable)
//             for (size_t t = 0; t < k; ++t)
//                 acc += (int32_t)A_row[t] * (int32_t)B_row[t];
//             C_row[col] = acc;
//         }
//     }
// }

// // =============================================================================
// // 顶层接口：自动选择 SME 或标量
// //
// // 输入：
// //   A[m × k]  行主序 int8
// //   B[n × k]  行主序 int8  （OS II 的 B8i 格式）
// //   C[m × n]  行主序 int32 输出（会被覆盖，不是累加）
// //   pack_A_buf, pack_B_buf：外部提供的打包缓冲区，避免每次 malloc
// //     大小：m*k 和 n*k 字节（与原始矩阵相同大小）
// // =============================================================================
// inline void gemm_int8_os2(
//     size_t m, size_t n, size_t k,
//     const int8_t* __restrict__ A,
//     const int8_t* __restrict__ B,
//     int32_t* __restrict__      C,
//     int8_t*  __restrict__      pack_A_buf,
//     int8_t*  __restrict__      pack_B_buf
// ) {
//     if (sme_compatible(m, n, k)) {
//         pack_A((int)m, (int)k, A, pack_A_buf);
//         pack_B_os2((int)n, (int)k, B, pack_B_buf);
//         sme_int8_gemm(pack_A_buf, pack_B_buf, C, (int)m, (int)k, (int)n);
//     } else {
//         scalar_gemm_os2(m, n, k, A, B, C);
//     }
// }

// } // namespace sme
// } // namespace cpu
// } // namespace oz2



// =============================================================================
// sme_gemm_os2_v2.hpp — SME INT8 GEMM 集成头（v2，正确封装版）
// =============================================================================
//
// 设计原则：
//   所有调用方只需调用 gemm_int8_os2()，内部自动完成：
//     1. 维度对齐检查
//     2. 打包（pack_A / pack_B）
//     3. sme_int8_gemm_v2 或标量回退
//   调用方不感知 SME 的存在。
//
// B 预打包优化接口（可选）：
//   当 B 在多次调用间不变时（OS II 典型场景），
//   调用方可使用 prepare_B_packed() 预打包，
//   再用 gemm_int8_os2_prepack() 跳过 pack_B 步骤。
//
// =============================================================================

#pragma once
#include <cstdint>
#include <cstring>
#include <cassert>
#include <vector>

// 汇编内核（sme_gemm_v2.s 或 sme_gemm_v3.s 提供）
extern "C" void sme_int8_gemm(
    const int8_t*  A_packed,   // [M/16][K/4][16][4]
    const int8_t*  B_packed,   // [N/16][K/4][16][4]
    int32_t*       C,          // [M][N] 行主序输出
    int M, int K, int N
);

namespace oz2 {
namespace cpu {
namespace sme {

// =============================================================================
// 内部工具：维度检查
// =============================================================================
inline bool sme_compatible(size_t m, size_t n, size_t k) {
    return (m % 16 == 0) && (n % 16 == 0) && (k % 4 == 0)
        && (m > 0) && (n > 0) && (k > 0);
}

// =============================================================================
// 内部工具：打包函数
// （对外不需要直接调用，但 bench 需要单独测量所以保持 inline public）
// =============================================================================

// pack_A: [M][K] 行主序 → [M/16][K/4][16][4]
// 访问模式：按 i_tile 块扫描，每行在 K 方向连续，cache 友好
inline void pack_A_fast(
    int M, int K,
    const int8_t* __restrict__ src,
    int8_t* __restrict__ dst
) {
    const int num_m_tiles = M / 16;
    const int num_k_grps  = K / 4;
    for (int i_tile = 0; i_tile < num_m_tiles; ++i_tile) {
        int8_t* dst_tile = dst + i_tile * K * 16;
        for (int ii = 0; ii < 16; ++ii) {
            const int8_t* src_row = src + (i_tile * 16 + ii) * K;
            for (int k_grp = 0; k_grp < num_k_grps; ++k_grp) {
                int8_t* dst_slot       = dst_tile + k_grp * 64 + ii * 4;
                const int8_t* src_slot = src_row  + k_grp * 4;
                dst_slot[0] = src_slot[0];
                dst_slot[1] = src_slot[1];
                dst_slot[2] = src_slot[2];
                dst_slot[3] = src_slot[3];
            }
        }
    }
}

// pack_B_os2: B8i[N][K] 行主序（OS II 约定）→ [N/16][K/4][16][4]
// B8i 已是 B_T 视角（每行是一个 filter），直接按 A 相同格式打包
inline void pack_B_os2_fast(
    int N, int K,
    const int8_t* __restrict__ src,
    int8_t* __restrict__ dst
) {
    const int num_n_tiles = N / 16;
    const int num_k_grps  = K / 4;
    for (int j_tile = 0; j_tile < num_n_tiles; ++j_tile) {
        int8_t* dst_tile = dst + j_tile * K * 16;
        for (int jj = 0; jj < 16; ++jj) {
            const int8_t* src_row = src + (j_tile * 16 + jj) * K;
            for (int k_grp = 0; k_grp < num_k_grps; ++k_grp) {
                int8_t* dst_slot       = dst_tile + k_grp * 64 + jj * 4;
                const int8_t* src_slot = src_row  + k_grp * 4;
                dst_slot[0] = src_slot[0];
                dst_slot[1] = src_slot[1];
                dst_slot[2] = src_slot[2];
                dst_slot[3] = src_slot[3];
            }
        }
    }
}

// =============================================================================
// 内部：标量回退（维度不对齐时使用）
// =============================================================================
inline void scalar_gemm_os2(
    size_t m, size_t n, size_t k,
    const int8_t* __restrict__ A,   // [m][k]
    const int8_t* __restrict__ B,   // [n][k]（B_T 视角）
    int32_t* __restrict__ C         // [m][n] 输出，会被覆盖
) {
    std::fill(C, C + m * n, int32_t(0));
    for (size_t row = 0; row < m; ++row) {
        const int8_t* A_row = A + row * k;
        int32_t*      C_row = C + row * n;
        for (size_t col = 0; col < n; ++col) {
            const int8_t* B_row = B + col * k;
            int32_t acc = 0;
            #pragma clang loop vectorize(enable)
            for (size_t t = 0; t < k; ++t)
                acc += (int32_t)A_row[t] * (int32_t)B_row[t];
            C_row[col] = acc;
        }
    }
}

// =============================================================================
// ── 核心公开接口 ──────────────────────────────────────────────────────────────
// =============================================================================

// -----------------------------------------------------------------------------
// gemm_int8_os2()
//
// 统一入口：调用方只调这一个函数，内部自动选择 SME 或标量。
//
// 输入：
//   A[m × k]  int8，行主序
//   B[n × k]  int8，行主序（OS II 的 B8i 格式，即 B_T 视角）
//   C[m × n]  int32，行主序，输出（会被完全覆盖）
//   pack_A_buf[m × k]  调用方提供的临时缓冲，用于打包 A
//   pack_B_buf[n × k]  调用方提供的临时缓冲，用于打包 B
//
// 注意：pack_A_buf / pack_B_buf 大小与输入矩阵相同（打包不改变元素数量）
// -----------------------------------------------------------------------------
inline void gemm_int8_os2(
    size_t m, size_t n, size_t k,
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    int32_t* __restrict__      C,
    int8_t*  __restrict__      pack_A_buf,
    int8_t*  __restrict__      pack_B_buf
) {
    if (sme_compatible(m, n, k)) {
        pack_A_fast     ((int)m, (int)k, A, pack_A_buf);
        pack_B_os2_fast ((int)n, (int)k, B, pack_B_buf);
        sme_int8_gemm(pack_A_buf, pack_B_buf, C, (int)m, (int)k, (int)n);
    } else {
        scalar_gemm_os2(m, n, k, A, B, C);
    }
}

// -----------------------------------------------------------------------------
// B 预打包优化接口（可选，适用于 B 在多次调用间不变的场景）
// -----------------------------------------------------------------------------

// Step1：在 Part1 完成后调用一次，预打包所有模数的 B
// all_B_packed 大小 = num_moduli * n * k 字节（与 B8i_all 相同）
inline void prepare_B_packed(
    size_t num_moduli,
    size_t n, size_t k,
    const int8_t* __restrict__ B8i_all,     // [num_moduli][n × k]
    int8_t* __restrict__       all_B_packed // [num_moduli][n × k]，已分配
) {
    if (!sme_compatible(16, n, k)) return;  // 维度不对齐则跳过
    const size_t sizeB = n * k;
    for (size_t i = 0; i < num_moduli; ++i) {
        pack_B_os2_fast(
            (int)n, (int)k,
            B8i_all    + i * sizeB,
            all_B_packed + i * sizeB
        );
    }
}

// Step2：Part2 循环中，使用已预打包的 B，只在循环内打包 A
// 当 B 固定（如卷积滤波器）时，此接口比 gemm_int8_os2 减少约 50% 打包开销
inline void gemm_int8_os2_prepack(
    size_t m, size_t n, size_t k,
    const int8_t* __restrict__ A,            // [m × k]
    const int8_t* __restrict__ B_packed,     // [n × k] 已预打包（来自 prepare_B_packed）
    int32_t* __restrict__      C,            // [m × n] 输出
    int8_t*  __restrict__      pack_A_buf    // [m × k] 临时缓冲
) {
    if (sme_compatible(m, n, k)) {
        pack_A_fast((int)m, (int)k, A, pack_A_buf);
        sme_int8_gemm(pack_A_buf, B_packed, C, (int)m, (int)k, (int)n);
    } else {
        // 标量回退：B_packed 此时是原始 B（未预打包路径下不会调用此函数）
        // 安全起见仍提供回退，但逻辑上 sme_compatible 为 false 时
        // 调用方应使用 gemm_int8_os2() 而非此函数
        scalar_gemm_os2(m, n, k, A, B_packed, C);
    }
}

} // namespace sme
} // namespace cpu
} // namespace oz2