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

#include "../../include/common/table.hpp"
#include "../../include/common/ozaki_traits.hpp"

#include "../../include/cpu/cpu_scaling_fast.hpp"
#include "../../include/cpu/cpu_scaling_accu.hpp"
#include "../../include/cpu/cpu_conv32i_2_8i.hpp"
#include "../../include/cpu/cpu_inverse_scaling.hpp"


// extern "C" void sme_int8_gemm_adaptive(const int8_t* A, const int8_t* B, int32_t* C, int m, int k, int n);

//     // ============================================================================
//     // SME 包装函数（处理维度检查和回退）
//     // ============================================================================
//     static void sme_gemm_int8(
//         size_t m, size_t n, size_t k,
//         const int8_t* A, size_t lda,
//         const int8_t* B, size_t ldb,
//         int32_t* C, size_t ldc
//     ) {
//         // 检查维度是否适合 SME 优化
//         bool use_sme = (m > 0 && n > 0 && k > 0);
        
//         // 检查 leading dimensions 是否符合预期
//         if (lda != k || ldb != k || ldc != n) {
//             use_sme = false;
//         }
        
//         // 检查矩阵大小是否适合 SME 分块策略
//         // SME 在较大的矩阵上效果更好
//         if (m * n * k < 64 * 64 * 64) {
//             use_sme = false;
//         }
        
//         if (use_sme) {
//             // 使用 SME 汇编优化
//             sme_int8_gemm_adaptive(A, B, C, (int)m, (int)k, (int)n);
//         } else {
//             // 回退到原始三重循环
//             for (size_t row = 0; row < m; ++row) {
//                 const int8_t* A_row = A + row * lda;
//                 int32_t* C_row = C + row * ldc;
                
//                 for (size_t col = 0; col < n; ++col) {
//                     const int8_t* B_row = B + col * ldb;
                    
//                     int32_t acc = 0;
//                     for (size_t t = 0; t < k; ++t) {
//                         acc += static_cast<int32_t>(A_row[t]) * 
//                                static_cast<int32_t>(B_row[t]);
//                     }
//                     C_row[col] = acc;
//                 }
//             }
//         }
//     }

namespace oz2 {
namespace cpu {

    void printMat(std::vector<int8_t> M, int num){
        int i = 0;
        for(auto m : M){
            std::cout << (int)m << ' ';
            i++;
            if(i == num){
                std::cout << '\n';
                i = 0;
            }
        }
        std::cout << '\n';
    }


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

    // -------------------------------------------------
    // layout parameters
    // -------------------------------------------------
    const size_t lda8i = k;   // A8i is (m x k)
    const size_t ldb8i = k;   // B8i is (n x k)
    const size_t ldc32i = n;  // C32i is (m x n)
    const size_t ldc8i = n;

    const size_t sizeA8i = lda8i * m;
    const size_t sizeB8i = ldb8i * n;
    const size_t sizeC8i = ldc32i * m;

    const size_t offsetA     = sizeA8i * num_moduli;
    const size_t offsetB     = sizeB8i * num_moduli;

    const bool enable_skip_scalA = !fastmode;  // accurate模式需要额外空间
    const bool enable_skip_scalB = !fastmode;

    const unsigned num_A8i = num_moduli + (enable_skip_scalA ? 1 : 0);
    const unsigned num_B8i = num_moduli + (enable_skip_scalB ? 1 : 0);

    bool P_is_double = (num_moduli <= 7);



    // -------------------------------------------------
    // buffers
    // -------------------------------------------------
    std::vector<int16_t> sftA(m), sftB(n);

    std::vector<int8_t> A8i(num_A8i * sizeA8i);
    std::vector<int8_t> B8i(num_B8i * sizeB8i);

    std::vector<int32_t> C32i(sizeC8i);
    std::vector<int8_t>  C8i(num_moduli * sizeC8i);

    // -------------------------------------------------
    // 1. scaling
    // -------------------------------------------------
    const unsigned table_idx = num_moduli - 2;

    if (fastmode) {
        oz2::cpu::fast::scaling_fast_fp64(
            CublasOperation::N, // op_A
            CublasOperation::N, // op_B
            m, n, k,
            num_moduli,
            A, lda,
            A8i.data(), lda8i, sizeA8i,
            sftA.data(),
            B, ldb,
            B8i.data(), ldb8i, sizeB8i,
            sftB.data(),
            table_idx,
            false,  // skip_scalA
            false  // skip_scalB
        );
    } else {
        // accurate模式：传递高8位数据指针
        int8_t*  A8i_high = enable_skip_scalA ? A8i.data() + offsetA : nullptr;
        int8_t*  B8i_high = enable_skip_scalB ? B8i.data() + offsetB : nullptr;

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
    // --------------- debug ---------------------
    // std::cout << "Scaled Matrix A" <<'\n';
    // printMat(A8i, k);
    // std::cout << '\n';
    // std::cout << "Scaled and transposed Matrix B" <<'\n';
    // printMat(B8i, k);

    // -------------------------------------------------
    // 2. per-modulus GEMM + mod
    // -------------------------------------------------

    // 注意：A8i 是 m x k（行主序），B8i 是 n x k（行主序）
    // 我们需要计算 C = A * B^T，其中 B^T 是 k x n
    // 结果 C 应该是 m x n

    for (size_t i = 0; i < num_moduli; ++i) {
        const int8_t* Ai = A8i.data() + i * sizeA8i;
        const int8_t* Bi = B8i.data() + i * sizeB8i;
        int8_t*       Ci = C8i.data() + i * sizeC8i;
        
        std::fill(C32i.begin(), C32i.end(), 0);
        
        // 行主序版本：C[m, n] = A[m, k] × B^T[k, n]
        // 注意：B8i 存储的是 n x k（行主序），所以 B^T 是 k x n
        
        // 按行主序遍历结果矩阵 C 的每一行（m 行）
        for (size_t row = 0; row < m; ++row) {
            // A 的第 row 行
            const int8_t* A_row = Ai + row * lda8i;
            // C 的第 row 行
            int32_t* C_row = C32i.data() + row * ldc32i;
            
            // 对于结果矩阵 C 的第 row 行，计算与 B^T 的每一列的点积
            // 实际上就是 A 的第 row 行与 B 的每一行（即 B^T 的每一列）的点积
            for (size_t col = 0; col < n; ++col) {
                const int8_t* B_row = Bi + col * ldb8i;
                
                int32_t acc = 0;
                
                // 计算点积：A[row, :] · B[col, :]^T
                // 这等价于 A[row, :] · B^T[:, col]
                #pragma clang loop vectorize(enable) interleave(enable)
                for (size_t t = 0; t < k; ++t) {
                    acc += static_cast<int32_t>(A_row[t]) * static_cast<int32_t>(B_row[t]);
                }
                
                // 将结果存储到 C[row, col]
                C_row[col] = acc;

                // std::cout << "C32i" << acc << ' ';
            }
            // std::cout << '\n';
        }

            // C8i = mod(C32i, p[i])
            conv32i_2_8i_cpu(
                i,
                sizeC8i,
                C32i.data(),
                Ci
            );
    }

    // std::cout << '\n';
    // printMat(C8i, ldc8i);


    // -------------------------------------------------
    // 3. inverse scaling + CRT
    // -------------------------------------------------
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
