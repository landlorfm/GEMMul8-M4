#pragma once

#include <cstddef>
#include <cmath>
#include <algorithm>

// ============================================================
// sme_config.hpp
// SME2 hardware constants and blocking parameter selection
//
// Two modes:
//   1. compute_block_param()  – runtime adaptive (default)
//   2. get_paper_param()      – fixed table for reproducible
//                               paper experiments
// ============================================================

namespace oz2 {
namespace sme {

// ────────────────────────────────────────────
// Hardware constants (Apple M4, SVL = 128 bit)
// ────────────────────────────────────────────
constexpr size_t SVL_BITS      = 128;
constexpr size_t SVL_BYTES     = SVL_BITS / 8;          // 16
constexpr size_t TILE          = SVL_BYTES;              // 16 INT8 per SVE vector
                                                          // → ZA tile = 16×16 INT32

constexpr size_t L1_BYTES      = 192 * 1024;             // 192 KB (performance core)
constexpr size_t L2_BYTES      = 16  * 1024 * 1024;      // 16 MB

// Budget for C8i local buffer inside tile_pipeline (targets L1)
// Remaining L1 after C8i: used for A and B blocks
constexpr size_t C8I_BUDGET    = 64  * 1024;             // 64 KB
constexpr size_t S_MAX         = 20;                     // max num_moduli supported

// ────────────────────────────────────────────
// Block parameter struct
// ────────────────────────────────────────────
struct BlockParam {
    size_t Mc;   // output tile rows    (multiple of TILE=16)
    size_t Nc;   // output tile cols    (multiple of TILE=16)
    size_t Kc;   // inner dimension     (multiple of TILE=16)
};

// ────────────────────────────────────────────
// Helper: round down to nearest multiple of TILE
// ────────────────────────────────────────────
inline size_t align_down(size_t v) {
    size_t r = (v / TILE) * TILE;
    return (r == 0) ? TILE : r;
}

// ────────────────────────────────────────────
// Adaptive block parameter computation
//
// Constraints satisfied simultaneously:
//   (A)  Mc*Kc + Nc*Kc + 4*Mc*Nc   ≤ L1_BYTES   (A+B+C32i in L1)
//   (B)  num_moduli * Mc * Nc       ≤ C8I_BUDGET  (C8i local buf)
//   (C)  Mc, Nc, Kc  multiples of TILE
//   (D)  Kc ≤ k,  Mc ≤ m,  Nc ≤ n
// ────────────────────────────────────────────
inline BlockParam compute_block_param(
    size_t m, size_t n, size_t k,
    unsigned num_moduli
) {
    // ── Step 1: Kc ──
    // Available budget for A+B+C32i = L1 - C8I_BUDGET
    // With Mc=Nc=64: 2*64*Kc + 4*64*64 <= L1 - C8I_BUDGET
    //   128*Kc <= (192-64)*1024 - 16384 = 114688
    //   Kc <= 896 → take 512 (safe, TILE-aligned)
    size_t Kc = 512;
    Kc = std::min(Kc, k);
    Kc = align_down(Kc);

    // ── Step 2: Mc = Nc from constraint (B) ──
    //   Mc^2 ≤ C8I_BUDGET / num_moduli
    size_t Mc_c8i = align_down(
        static_cast<size_t>(std::sqrt(
            static_cast<double>(C8I_BUDGET) / num_moduli
        ))
    );

    // ── Step 3: Mc = Nc from constraint (A) with Mc=Nc ──
    //   4*Mc^2 + 2*Kc*Mc - L1_BYTES ≤ 0
    //   Mc = (-2*Kc + sqrt(4*Kc^2 + 16*L1)) / 8
    double disc    = 4.0 * static_cast<double>(Kc) * Kc
                   + 16.0 * static_cast<double>(L1_BYTES);
    size_t Mc_l1   = align_down(
        static_cast<size_t>(
            (-2.0 * Kc + std::sqrt(disc)) / 8.0
        )
    );

    size_t Mc = std::min(Mc_c8i, Mc_l1);
    size_t Nc = Mc;   // symmetric square tile

    // ── Step 4: Large-matrix floor ──
    // For m >= 8192, ensure Mc/Nc >= 64 to amortise loop overhead.
    // Re-check constraint (A): 64*Kc + 64*Kc + 4*64*64 ≤ L1
    if (m >= 8192 || n >= 8192) {
        const size_t MC_FLOOR = 64;
        size_t mem_check = 2 * MC_FLOOR * Kc + 4 * MC_FLOOR * MC_FLOOR;
        if (mem_check <= L1_BYTES)
            Mc = Nc = std::max(Mc, MC_FLOOR);
    }

    // ── Step 5: Clamp to actual matrix dimensions ──
    Mc = std::min(Mc, m);
    Nc = std::min(Nc, n);
    // Re-align after clamping (m or n might not be multiple of TILE)
    Mc = align_down(Mc);
    Nc = align_down(Nc);

    return {Mc, Nc, Kc};
}

// ────────────────────────────────────────────
// Fixed parameter table for paper experiments
// Chosen to match the four benchmark sizes in
// the original Ozaki Scheme II paper (Table 3/4)
// ────────────────────────────────────────────
struct BlockParamFixed {
    size_t matrix_size;   // m = n = k threshold
    size_t Mc, Nc, Kc;
};

inline constexpr BlockParamFixed PAPER_PARAMS[] = {
    // size   Mc   Nc    Kc
    // Constraint: Mc*Kc + Nc*Kc + 4*Mc*Nc <= L1 - C8I_BUDGET(64KB)
    // Available for A+B+C32i = 192-64 = 128KB
    // 64*Kc + 64*Kc + 4*64*64 = 128*Kc + 16384 <= 131072
    // Kc <= (131072-16384)/128 = 894 → take 512 (align to TILE)
    { 1024,   64,  64,  512 },
    { 4096,   64,  64,  512 },
    { 8192,   64,  64,  512 },
    { 16384,  64,  64,  512 },
};

// Return the fixed params for the smallest entry >= m.
// Falls back to the largest entry for m > 16384.
inline BlockParam get_paper_param(size_t m) {
    for (const auto& p : PAPER_PARAMS)
        if (m <= p.matrix_size)
            return {p.Mc, p.Nc, p.Kc};
    const auto& last = PAPER_PARAMS[sizeof(PAPER_PARAMS)/sizeof(PAPER_PARAMS[0]) - 1];
    return {last.Mc, last.Nc, last.Kc};
}

// ────────────────────────────────────────────
// Verify a BlockParam fits in L1 (debug helper)
// Returns true if all constraints are satisfied
// ────────────────────────────────────────────
inline bool check_block_param(const BlockParam& p, unsigned num_moduli) {
    // A块 + B块 + C32i必须在 L1 - C8I_BUDGET 内
    size_t mem_ab_c32 = (p.Mc + p.Nc) * p.Kc          // INT8 A + B
                      + 4 * p.Mc * p.Nc;               // INT32 C
    // C8i局部buffer独立占用C8I_BUDGET
    size_t mem_c8i    = num_moduli * p.Mc * p.Nc;
    return (mem_ab_c32 <= L1_BYTES - C8I_BUDGET) &&
           (mem_c8i    <= C8I_BUDGET);
}

} // namespace sme
} // namespace oz2