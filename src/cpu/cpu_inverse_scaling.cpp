// ============================================================
// cpu_inverse_scaling.cpp
// Phase 1 CPU reference: CRT reconstruction + inverse scaling
// ============================================================

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream> // debug

#include "../../include/common/table.hpp"
#include "../../include/common/ozaki_traits.hpp"
// #include "../common/ozaki_types.hpp"

namespace oz2 {
namespace cpu {

// // ------------------------------------------------------------
// // invscal_cpu_fp64
// //
// // Reconstruct one scalar from CRT residues and undo scaling.
// //
// // This is the CPU equivalent of inverse_scaling_real.cu
// // (restricted to num_moduli <= 7, double precision only)
// // ------------------------------------------------------------
// static inline double invscal_cpu_fp64(
//     unsigned        num_moduli,
//     size_t          incC8i,
//     const int8_t*   C8i, // 指向 C8i 第一个C`矩阵中的某一元素位置的指针
//     double          P,
//     double          invP,
//     int16_t         sft
// ) {

//     const unsigned table_idx = num_moduli - 2;

//     // ------------------------------
//     // 1. CRT accumulation
//     //    C64f = sum_i qPi[i] * C_i
//     // ------------------------------
//     double C64f = 0.0;
//     for (unsigned i = 0; i < num_moduli; ++i) {// 
//         const double qiPi = table::qPi_1[table_idx][i];
//         const double ci   = static_cast<double>(C8i[i * incC8i]); // 取出所有C`矩阵同一位置的元素
//         C64f = std::fma(qiPi, ci, C64f); // 相乘并加和
//     }

//     // ------------------------------
//     // 2. Modular reduction
//     //    C = C64f - round(C64f / P) * P
//     // ------------------------------
//     const double q      = std::rint(invP * C64f);
//     const double CRTval = std::fma(P, q, C64f);

//     // ------------------------------
//     // 3. Inverse scaling
//     // ------------------------------
//     // std::cout << std::scalbn(CRTval, sft) << ' ';
//     // std::cout << '\n';
//     return std::scalbn(CRTval, sft);
// }

// // ------------------------------------------------------------
// // inverse_scaling_cpu_fp64
// //
// // C := alpha * A*B + beta * C
// // where A*B is represented by CRT residues C8i
// // ------------------------------------------------------------
// void inverse_scaling_fp64(
//     bool P_is_double,
//     unsigned        num_moduli,
//     size_t          m,
//     size_t          n,
//     const int8_t*   C8i,
//     size_t          ldc8i,
//     size_t          incC8i,
//     double*         C,
//     size_t          ldc,
//     const int16_t*  sftA,
//     const int16_t*  sftB,
//     double          alpha,
//     double          beta
// ) {
//     assert(num_moduli >= 2);

//     const unsigned table_idx = num_moduli - 2;
//     const double   invP = table::invP[table_idx];
//     // const double   P    = table::P[table_idx].x;

//     if(P_is_double){
//         const double P = table::P[table_idx].x;

//     } else {
//         const double2 P = table::P[table_idx];

//     }
    
//     // for (size_t row = 0; row < m; ++row) {
//     //     for (size_t col = 0; col < n; ++col) {

//     //         const size_t c8i_idx = row * ldc8i + col;
//     //         const int16_t sft    = sftA[row] + sftB[col];

//     //         const double AB = invscal_cpu_fp64(
//     //             num_moduli,
//     //             incC8i,
//     //             C8i + c8i_idx,
//     //             P,
//     //             invP,
//     //             sft
//     //         );

//     //         const size_t c_idx = row * ldc + col;
//     //         C[c_idx] = alpha * AB + beta * C[c_idx];
//     //     }
//     }
    
// }


static inline double invscal_cpu_fp64_double(
    unsigned        num_moduli,
    size_t          incC8i,
    const int8_t*   C8i,
    double          P,
    double          invP,
    int16_t         sft
) {
    // ------------------------------
    // 1. CRT accumulation
    //    C64f = sum_i qPi[i] * C_i
    // ------------------------------
    double C64f = 0.0;
    const unsigned table_idx = num_moduli-2;
    for (unsigned i = 0; i < num_moduli; ++i) {// 
        const double qiPi = table::qPi_1[table_idx][i];
        const double ci   = static_cast<double>(C8i[i * incC8i]); // 取出所有C`矩阵同一位置的元素
        C64f = std::fma(qiPi, ci, C64f); // 相乘并加和
    }

    // ------------------------------
    // 2. Modular reduction
    //    C = C64f - round(C64f / P) * P
    // ------------------------------
    const double qout      = std::rint(invP * C64f);
    const double CRTval = std::fma(P, qout, C64f);

    // ------------------------------
    // 3. Inverse scaling
    // ------------------------------
    // std::cout << std::scalbn(CRTval, sft) << ' ';
    // std::cout << '\n';
    return std::scalbn(CRTval, sft);
}



static inline double invscal_cpu_fp64_double2(
    unsigned        num_moduli,
    size_t          incC8i,
    const int8_t*   C8i,
    const double2&  P,
    double          invP,
    int16_t         sft
) {
    double2 C64f{0.0, 0.0};

    const auto* qPi = table::qPi_2[num_moduli - 8]; // [num_moduli][2]

    for (unsigned i = 0; i < num_moduli; ++i) {
        const double ci = static_cast<double>(C8i[i * incC8i]);
        C64f.x = std::fma(qPi[i][0], ci, C64f.x);
        C64f.y = std::fma(qPi[i][1], ci, C64f.y);
    }


    const double quot = std::rint(invP * C64f.x);

    // 等价于 CUDA：
    // fma(P.y, quot, fma(P.x, quot, C64f.x) + C64f.y)
    const double CRT_ans =
        std::fma(P.y, quot,
            std::fma(P.x, quot, C64f.x) + C64f.y);

    return std::scalbn(CRT_ans, sft);
}




void inverse_scaling_fp64(
    bool            P_is_double,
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

    const unsigned table_idx = num_moduli - 2;
    const double   invP = table::invP[table_idx];
    //P_is_double = true;

    if (P_is_double) {
        const double P = table::P[table_idx].x;

        for (size_t row = 0; row < m; ++row) {
            for (size_t col = 0; col < n; ++col) {

                const size_t c8i_idx = row * ldc8i + col;
                const int16_t sft    = sftA[row] + sftB[col];

                const double AB = invscal_cpu_fp64_double(
                    num_moduli,
                    incC8i,
                    C8i + c8i_idx,
                    P,
                    invP,
                    sft
                );

                const size_t c_idx = row * ldc + col;
                C[c_idx] = alpha * AB + beta * C[c_idx];
            }
        }
    } else {
        const double2 P = table::P[table_idx];

        for (size_t row = 0; row < m; ++row) {
            for (size_t col = 0; col < n; ++col) {

                const size_t c8i_idx = row * ldc8i + col;
                const int16_t sft    = sftA[row] + sftB[col];

                const double AB = invscal_cpu_fp64_double2(
                    num_moduli,
                    incC8i,
                    C8i + c8i_idx,
                    P,
                    invP,
                    sft
                );

                const size_t c_idx = row * ldc + col;
                C[c_idx] = alpha * AB + beta * C[c_idx];
            }
        }
    }
}
    


} // namespace cpu
} // namespace oz2
