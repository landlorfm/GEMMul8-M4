#include <vector>
#include <cstdint>
#include <cassert>
#include <cstring>

#ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
    //#include <Accelerate/BNNS.h>
    
#else
    #include <cblas.h>
#endif

#include<iostream> // debug

#include "../common/table.hpp"
#include "../common/ozaki_traits.hpp"

#include "cpu_scaling_fast.hpp"
#include "cpu_scaling_accu.hpp"
#include "cpu_conv32i_2_8i.hpp"
#include "cpu_inverse_scaling.hpp"

namespace oz2 {
namespace cpu {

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
    assert(num_moduli <= 7);   // Phase 1 限制

    // -------------------------------------------------
    // layout parameters
    // -------------------------------------------------
    const size_t lda8i = k;   // A8i is (k x m)
    const size_t ldb8i = k;   // B8i is (k x n)
    const size_t ldc32i = m;  // C32i is (m x n)
    const size_t ldc8i = m;

    const size_t sizeA8i = lda8i * m;
    const size_t sizeB8i = ldb8i * n;
    const size_t sizeC8i = ldc32i * n;

    // const size_t lda8i = k;   // A8i is (m x k)
    // const size_t ldb8i = k;   // B8i is (k x n)
    // const size_t ldc32i = m;  // C32i is (m x n)
    // const size_t ldc8i = m;

    // const size_t sizeA8i = lda8i * m;
    // const size_t sizeB8i = ldb8i * n;
    // const size_t sizeC8i = ldc32i * n;


    // -------------------------------------------------
    // buffers
    // -------------------------------------------------
    std::vector<int16_t> sftA(m), sftB(n);

    std::vector<int8_t> A8i(num_moduli * sizeA8i);
    std::vector<int8_t> B8i(num_moduli * sizeB8i);

    std::vector<int32_t> C32i(sizeC8i);
    std::vector<int8_t>  C8i(num_moduli * sizeC8i);

    // -------------------------------------------------
    // 1. scaling
    // -------------------------------------------------
    if (fastmode) {
        oz2::cpu::fast::scaling_fast_fp64(
            m, n, k,
            num_moduli,
            A, lda,
            A8i.data(), lda8i, sizeA8i,
            sftA.data(),
            B, ldb,
            B8i.data(), ldb8i, sizeB8i,
            sftB.data()
        );
    } else {
        oz2::cpu::accu::scaling_accu_fp64(
            m, n, k,
            num_moduli,
            A, lda,
            A8i.data(), lda8i, sizeA8i,
            sftA.data(),
            B, ldb,
            B8i.data(), ldb8i, sizeB8i,
            sftB.data()
        );
    }

    // -------------------------------------------------
    // 2. per-modulus GEMM + mod
    // -------------------------------------------------

    // for (size_t i = 0; i < num_moduli; ++i) {
    //     const int8_t* Ai = A8i.data() + i * sizeA8i;
    //     const int8_t* Bi = B8i.data() + i * sizeB8i;
    //     int8_t*       Ci = C8i.data() + i * sizeC8i;

    //     // clear C32i
    //     std::fill(C32i.begin(), C32i.end(), 0);

    //     // C32i = A8i * B8i
    //     for (size_t col = 0; col < n; ++col) {
    //         for (size_t row = 0; row < m; ++row) {
    //             int32_t acc = 0;
    //             for (size_t t = 0; t < k; ++t) {
    //                 const int8_t a = Ai[row * lda8i + t]; // A8i is transposed
    //                 const int8_t b = Bi[col * ldb8i + t];
    //                 acc += static_cast<int32_t>(a) * static_cast<int32_t>(b);
    //             }
    //             C32i[col * ldc32i + row] = acc;
    //         }
    //     }

    for (size_t i = 0; i < num_moduli; ++i) {
        const int8_t* Ai = A8i.data() + i * sizeA8i;
        const int8_t* Bi = B8i.data() + i * sizeB8i;
        int8_t*       Ci = C8i.data() + i * sizeC8i;
    
        std::fill(C32i.begin(), C32i.end(), 0);
    
        // 方法1: 使用 vDSP 向量点积 (Accelerate 优化)
        // C[m, n] = A[m, k] × B[k, n]
        
        for (size_t col = 0; col < n; ++col) {
            const int8_t* B_col = Bi + col * ldb8i;
            int32_t* C_col = C32i.data() + col * ldc32i;
            
            for (size_t row = 0; row < m; ++row) {
                const int8_t* A_row = Ai + row * lda8i;
                
                // 使用 Accelerate 的向量点积
                // 虽然 vDSP 主要是浮点，但可以用 vDSP_dotpr_s8s32
                // 如果没有这个函数，我们手动调用但让编译器向量化
                
                int32_t acc = 0;
                
                // 这个循环会被编译器向量化为 NEON 指令
                #pragma clang loop vectorize(enable) interleave(enable)
                for (size_t t = 0; t < k; ++t) {
                    acc += static_cast<int32_t>(A_row[t]) * static_cast<int32_t>(B_col[t]);
                }
                
                C_col[row] = acc;
            }
        }

            // C8i = mod(C32i, p[i])
            conv32i_2_8i(
                i,
                sizeC8i,
                C32i.data(),
                Ci
            );
    }


    // -------------------------------------------------
    // 3. inverse scaling + CRT
    // -------------------------------------------------
    inverse_scaling_fp64(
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
