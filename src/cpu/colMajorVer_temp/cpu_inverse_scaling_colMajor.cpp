// ============================================================
// cpu_inverse_scaling.cpp
// Phase 1 CPU reference: CRT reconstruction + inverse scaling
// ============================================================

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream> // debug

#include "../common/table.hpp"
#include "../common/ozaki_traits.hpp"
// #include "../common/ozaki_types.hpp"

namespace oz2 {
namespace cpu {

// ------------------------------------------------------------
// invscal_cpu_fp64
//
// Reconstruct one scalar from CRT residues and undo scaling.
//
// This is the CPU equivalent of inverse_scaling_real.cu
// (restricted to num_moduli <= 7, double precision only)
// ------------------------------------------------------------
static inline double invscal_cpu_fp64(
    unsigned        num_moduli,
    size_t          incC8i,
    const int8_t*   C8i,
    double          P,
    double          invP,
    int16_t         sft
) {
    // Phase 1 restriction: qPi_1 table only
    assert(num_moduli >= 2 && num_moduli <= 7);

    const unsigned table_idx = num_moduli - 2;

    // ------------------------------
    // 1. CRT accumulation
    //    C64f = sum_i qPi[i] * C_i
    // ------------------------------
    double C64f = 0.0;
    for (unsigned i = 0; i < num_moduli; ++i) {
        const double qiPi = table::qPi_1[table_idx][i];
        const double ci   = static_cast<double>(C8i[i * incC8i]);
        C64f = std::fma(qiPi, ci, C64f);
    }

    // ------------------------------
    // 2. Modular reduction
    //    C = C64f - round(C64f / P) * P
    // ------------------------------
    const double q      = std::rint(invP * C64f);
    const double CRTval = std::fma(P, q, C64f);

    // ------------------------------
    // 3. Inverse scaling
    // ------------------------------
    // std::cout << std::scalbn(CRTval, sft) << ' ';
    // std::cout << '\n';
    return std::scalbn(CRTval, sft);
}

// ------------------------------------------------------------
// inverse_scaling_cpu_fp64
//
// C := alpha * A*B + beta * C
// where A*B is represented by CRT residues C8i
// ------------------------------------------------------------
void inverse_scaling_fp64(
    unsigned        num_moduli,
    size_t          m,
    size_t          n,
    const int8_t*   C8i,
    size_t          ldc8i,
    size_t          incC8i,
    double*         C,
    size_t          ldc,
    const int16_t*  sftA,
    const int16_t*  sftB,
    double          alpha,
    double          beta
) {
    assert(num_moduli >= 2 && num_moduli <= 7);

    const unsigned table_idx = num_moduli - 2;
    const double   P    = table::P[table_idx].x;
    const double   invP = table::invP[table_idx];

    for (size_t col = 0; col < n; ++col) {
        for (size_t row = 0; row < m; ++row) {

            const size_t c8i_idx = col * ldc8i + row;
            const int16_t sft    = sftA[row] + sftB[col];

            const double AB = invscal_cpu_fp64(
                num_moduli,
                incC8i,
                C8i + c8i_idx,
                P,
                invP,
                sft
            );

            const size_t c_idx = col * ldc + row;
            C[c_idx] = alpha * AB + beta * C[c_idx];
        }
    }
    
}

} // namespace cpu
} // namespace oz2
