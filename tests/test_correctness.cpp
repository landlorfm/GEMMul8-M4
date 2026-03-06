// #include <iostream>
// #include <vector>
// #include <random>
// #include <algorithm>
// #include <cmath>
// #include <cassert>

// #include "../src/cpu/cpu_dgemm_baseline.hpp"
// #include "../src/cpu/cpu_gemm_os2_origin.hpp"
// #include "make_matrix.hpp"




// void printMat(std::vector<double> M, int num){
//     int i = 0;
//     for(auto m : M){
//         std::cout << m << ' ';
//         i++;
//         if(i == num){
//             std::cout << '\n';
//             i = 0;
//         }
//     }
//     std::cout << '\n';
// }


// //------------------------------------------------------
// // Utility: compute relative error
// //------------------------------------------------------
// static double rel_error(double ref, double val) {
//     const double denom = std::max(1.0, std::fabs(ref));
//     return std::fabs(val - ref) / denom;
// }

// //------------------------------------------------------
// // Phase 1 correctness test
// //------------------------------------------------------
// int main() {
//     // --------------------------------------------------
//     // Test configuration (keep SMALL for debugging)
//     // --------------------------------------------------
//     constexpr size_t m = 1024;
//     constexpr size_t n = 1024;
//     constexpr size_t k = 1024;

//     const size_t lda = k;
//     const size_t ldb = n;
//     const size_t ldc = n;


//     const unsigned num_moduli = 18;   

//     const double alpha = 1.0;
//     const double beta  = 0.0;

//     std::cout << "Phase 1 CPU Ozaki II correctness test\n";
//     std::cout << "-------------------------------------\n";
//     std::cout << "Matrix size: " << m << " x " << n
//               << " x " << k << "\n";
//     std::cout << "num_moduli = " << num_moduli << "\n\n";

//     // --------------------------------------------------
//     // Allocate matrices (column-major)
//     // --------------------------------------------------
//     std::vector<double> A(m * k);
//     std::vector<double> B(k * n);
//     std::vector<double> C_ref(m * n, 0.0);
//     std::vector<double> C_os2(m * n, 0.0);

//     // --------------------------------------------------
//     // Random initialization
//     // --------------------------------------------------
//     // std::mt19937 rng(42);
//     // std::uniform_real_distribution<double> dist(-1.0, 1.0);

//     // for (double& x : A) x = dist(rng);
//     // for (double& x : B) x = dist(rng);
//     makemat::cpu::randmat_cpu(m, k, A.data(), 0.5, 123456ULL);
//     makemat::cpu::randmat_cpu(k, n, B.data(), 0.5, 123456ULL);

//     // std::cout << "Original Matrix A" <<'\n';
//     // printMat(A, k);
//     // std::cout << '\n';
//     // std::cout << "Original Matrix B" <<'\n';
//     // printMat(B, n);

//     // --------------------------------------------------
//     // Reference: FP64 BLAS
//     // --------------------------------------------------
//     oz2::cpu::gemm_dgemm_baseline(
//         m, n, k,
//         A.data(), lda,
//         B.data(), ldb,
//         C_ref.data(), ldc,
//         alpha, beta
//     );
//     // std::cout << '\n';
//     // std::cout << "cBlas dgemm Matrix C_ref" <<'\n';
//     // printMat(C_ref, n);

//     // --------------------------------------------------
//     // Test: CPU Ozaki II FP64
//     // --------------------------------------------------
//     oz2::cpu::gemm_os2_fp64(
//         m, n, k,
//         A.data(), lda,
//         B.data(), ldb,
//         C_os2.data(), ldc,
//         num_moduli,
//         alpha, beta,
//         false
//     );
//     // std::cout << '\n';
//     // std::cout << "os II gemm Matrix C_os2" <<'\n';
//     // printMat(C_os2, n);

//     // --------------------------------------------------
//     // Error analysis
//     // --------------------------------------------------
//     std::vector<double> errors;
//     errors.reserve(m * n);

//     // 列主序
//     // for (size_t j = 0; j < n; ++j) {
//     //     for (size_t i = 0; i < m; ++i) {
//     //         const size_t idx = i + j * ldc;
//     //         errors.push_back(
//     //             rel_error(C_ref[idx], C_os2[idx])
//     //         );
//     //         if(idx < 4){
//     //             std::cout<< C_ref[idx] << ' ' << C_os2[idx] << '\n';
//     //         }
//     //     }
//     // }

//     // 行主序
//     for(size_t i = 0; i < m; ++i){
//         for(size_t j = 0; j < n; ++j){
//             const size_t idx = i * ldc + j;
//             errors.push_back(
//                 rel_error(C_ref[idx], C_os2[idx])
//             );
//             if(idx < 4){
//                 std::cout<< C_ref[idx] << ' ' << C_os2[idx] << '\n';
//             }
            
//         }
//     }

//     std::sort(errors.begin(), errors.end());

//     const double max_err    = errors.back();
//     const double median_err = errors[errors.size() / 2];

//     std::cout << "max relative error    = " << max_err << "\n";
//     std::cout << "median relative error = " << median_err << "\n";

//     // --------------------------------------------------
//     // Pass / Fail criteria
//     // --------------------------------------------------
//     constexpr double tol_max    = 1e-12;
//     constexpr double tol_median = 1e-15;

//     if (max_err < tol_max && median_err < tol_median) {
//         std::cout << "\n# PASS (Phase 1 correctness)\n";
//         return 0;
//     } else {
//         std::cout << "\n# FAIL\n";
//         std::cout << "Tolerance:\n";
//         std::cout << "  max    < " << tol_max << "\n";
//         std::cout << "  median < " << tol_median << "\n";
//         return 1;
//     }
// }

#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cassert>
#include <iomanip>
#include <cstdio>

#include "../src/cpu/cpu_dgemm_baseline.hpp"
#include "../src/cpu/cpu_gemm_os2_origin.hpp"
#include "make_matrix.hpp"

//------------------------------------------------------
// Utility: compute relative error
//------------------------------------------------------
static double rel_error(double ref, double val) {
    if (std::isnan(val) || std::isinf(val)) return 1.0;
    const double denom = std::max(1.0, std::fabs(ref));
    return std::fabs(val - ref) / denom;
}

int main() {
    // --------------------------------------------------
    // 遍历参数配置
    // --------------------------------------------------
    std::vector<size_t> sizes = {256, 1024}; // 选两个典型规模
    std::vector<unsigned> moduli_counts = {4, 8, 12, 14, 16, 18}; // 选三个典型模数
    std::vector<bool> fast_modes = {false, true}; // Accu vs Fast

    const double alpha = 1.0;
    const double beta  = 0.0;

    std::cout << "=====================================================================================" << std::endl;
    std::cout << "   Ozaki II Accuracy Sweep: Size x Moduli x Mode (Accu vs Fast)" << std::endl;
    std::cout << "=====================================================================================" << std::endl;
    
    // 表头：增加 Mode 列
    printf("%-8s | %-8s | %-8s | %-15s | %-15s | %-6s\n", 
           "Size(N)", "Moduli", "Mode", "Max RelErr", "Median RelErr", "Status");
    printf("---------|----------|----------|-----------------|-----------------|--------\n");

    for (size_t n_val : sizes) {
        size_t m = n_val, n = n_val, k = n_val;
        const size_t lda = k, ldb = n, ldc = n;

        std::vector<double> A(m * k);
        std::vector<double> B(k * n);
        std::vector<double> C_ref(m * n, 0.0);
        
        makemat::cpu::randmat_cpu(m, k, A.data(), 0.5, 12345ULL);
        makemat::cpu::randmat_cpu(k, n, B.data(), 0.5, 67890ULL);

        // 基准计算
        oz2::cpu::gemm_dgemm_baseline(m, n, k, A.data(), lda, B.data(), ldb, C_ref.data(), ldc, alpha, beta);

        for (unsigned num_m : moduli_counts) {
            for (bool is_fast : fast_modes) {
                std::vector<double> C_os2(m * n, 0.0);

                // 执行 Ozaki II
                oz2::cpu::gemm_os2_fp64(
                    m, n, k, 
                    A.data(), lda, 
                    B.data(), ldb, 
                    C_os2.data(), ldc, 
                    num_m, 
                    alpha, beta, 
                    is_fast
                );

                // 误差分析
                std::vector<double> errors;
                errors.reserve(m * n);
                for (size_t i = 0; i < m * n; ++i) {
                    errors.push_back(rel_error(C_ref[i], C_os2[i]));
                }
                std::sort(errors.begin(), errors.end());

                double max_err = errors.back();
                double median_err = errors[errors.size() / 2];

                // 判定：Fast 模式下容忍度可以稍微放宽到 1e-10，Accu 建议 1e-12
                double tol = is_fast ? 1e-10 : 1e-12;
                const char* status = (max_err < tol) ? "PASS" : "FAIL";

                // 输出结果
                printf("%-8zu | %-8u | %-8s | %-15.5e | %-15.5e | %-6s\n", 
                       n_val, num_m, (is_fast ? "FAST" : "ACCU"), max_err, median_err, status);
            }
            // 在不同模数数量间画个细分线
            printf("---------|----------|----------|-----------------|-----------------|--------\n");
        }
        // 在不同矩阵规模间画个粗分线
        printf("=========|==========|==========|=================|=================|========\n");
    }

    std::cout << "Sweep test finished." << std::endl;
    return 0;
}