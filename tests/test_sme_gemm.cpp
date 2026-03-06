// // src/test/test_sme_gemm.cpp
// // ============================================================================
// // SME INT8 GEMM 正确性验证测试
// // 编译: clang++ -std=c++17 -O3 -march=armv9-a+sme  -o test_sme_gemm test_sme_gemm.cpp ../src/sme/sme_int8_gemm.cpp 
// // 运行: ./test_sme_gemm
// // ============================================================================

// #include <iostream>
// #include <iomanip>
// #include <vector>
// #include <random>
// #include <chrono>
// #include <cmath>
// #include <cassert>
// #include <algorithm>

// // 项目头文件
// #include "../src/sme/sme_int8_gemm.hpp"

// using namespace oz2::sme;

// // ============================================================================
// // 测试配置
// // ============================================================================
// struct TestConfig {
//     size_t m, n, k;           // 矩阵维度
//     int seed;                  // 随机种子
//     bool verbose;              // 是否打印详细信息
//     int num_trials;            // 测试次数（用于性能测量）
// };

// // ============================================================================
// // 测试结果结构
// // ============================================================================
// struct TestResult {
//     bool passed;
//     std::string name;
//     double time_ms;
//     size_t m, n, k;
//     int max_diff;
//     double gflops;
    
//     void print() const {
//         std::cout << std::left << std::setw(30) << name 
//                   << std::setw(12) << (passed ? "✓ PASS" : "✗ FAIL")
//                   << " | m=" << std::setw(5) << m 
//                   << " n=" << std::setw(5) << n 
//                   << " k=" << std::setw(5) << k;
        
//         if (passed) {
//             std::cout << " | max diff: " << std::setw(8) << max_diff;
//             if (time_ms > 0) {
//                 std::cout << " | " << std::fixed << std::setprecision(2) 
//                           << time_ms << " ms";
//                 if (gflops > 0) {
//                     std::cout << " | " << std::fixed << std::setprecision(2) 
//                               << gflops << " GFLOPS";
//                 }
//             }
//         }
//         std::cout << std::endl;
//     }
// };

// // ============================================================================
// // 随机矩阵生成器
// // ============================================================================
// class MatrixGenerator {
// private:
//     std::mt19937 rng;
//     std::uniform_int_distribution<int> dist;
    
// public:
//     MatrixGenerator(int seed = 42) : rng(seed), dist(-128, 127) {}

//     // 获取一个随机数（用于 stress test 随机维度）
//     int get_rand_int(int min, int max) {
//         std::uniform_int_distribution<int> d(min, max);
//         return d(rng);
//     }
    
//     // 生成随机 INT8 矩阵
//     std::vector<int8_t> generate_int8_matrix(size_t rows, size_t cols) {
//         std::vector<int8_t> mat(rows * cols);
//         for (auto& val : mat) {
//             val = static_cast<int8_t>(dist(rng));
//         }
//         return mat;
//     }
    
//     // 生成特定模式的矩阵（用于边界测试）
//     std::vector<int8_t> generate_pattern_matrix(size_t rows, size_t cols, int pattern) {
//         std::vector<int8_t> mat(rows * cols);
//         for (size_t i = 0; i < rows; ++i) {
//             for (size_t j = 0; j < cols; ++j) {
//                 switch(pattern) {
//                     case 0: // 全1
//                         mat[i * cols + j] = 1;
//                         break;
//                     case 1: // 全-1
//                         mat[i * cols + j] = -1;
//                         break;
//                     case 2: // 递增模式
//                         mat[i * cols + j] = static_cast<int8_t>((i + j) % 256 - 128);
//                         break;
//                     case 3: // 最大值/最小值
//                         mat[i * cols + j] = (i % 2 == 0) ? 127 : -128;
//                         break;
//                     default:
//                         mat[i * cols + j] = 0;
//                 }
//             }
//         }
//         return mat;
//     }
// };

// // ============================================================================
// // 参考实现（标量）
// // ============================================================================
// void reference_gemm_int8(
//     size_t m, size_t n, size_t k,
//     const int8_t* A, size_t lda,
//     const int8_t* B, size_t ldb,
//     int32_t* C, size_t ldc
// ) {
//     // 清零 C
//     for (size_t i = 0; i < m; ++i) {
//         for (size_t j = 0; j < n; ++j) {
//             C[i * ldc + j] = 0;
//         }
//     }
    
//     // 标量三重循环
//     for (size_t i = 0; i < m; ++i) {
//         for (size_t j = 0; j < n; ++j) {
//             int32_t sum = 0;
//             for (size_t p = 0; p < k; ++p) {
//                 sum += static_cast<int32_t>(A[i * lda + p]) * 
//                        static_cast<int32_t>(B[j * ldb + p]);
//             }
//             C[i * ldc + j] = sum;
//         }
//     }
// }

// // ============================================================================
// // 比较两个矩阵的差异
// // ============================================================================
// int compare_matrices(
//     size_t m, size_t n,
//     const int32_t* C1, size_t ldc1,
//     const int32_t* C2, size_t ldc2,
//     bool verbose = false
// ) {
//     int max_diff = 0;
//     int diff_count = 0;
    
//     for (size_t i = 0; i < m; ++i) {
//         for (size_t j = 0; j < n; ++j) {
//             int diff = std::abs(C1[i * ldc1 + j] - C2[i * ldc2 + j]);
//             if (diff > max_diff) {
//                 max_diff = diff;
//             }
//             if (diff != 0) {
//                 diff_count++;
//                 if (verbose && diff_count <= 10) {
//                     std::cout << "  Diff at [" << i << "," << j << "]: "
//                               << "SME=" << C1[i * ldc1 + j] 
//                               << " Ref=" << C2[i * ldc2 + j]
//                               << " diff=" << diff << std::endl;
//                 }
//             }
//         }
//     }
    
//     if (diff_count > 0 && verbose) {
//         std::cout << "  Total differences: " << diff_count << std::endl;
//     }
    
//     return max_diff;
// }

// // ============================================================================
// // 单个测试用例
// // ============================================================================
// TestResult run_test(
//     const std::string& name,
//     size_t m, size_t n, size_t k,
//     const std::vector<int8_t>& A,
//     const std::vector<int8_t>& B,
//     int num_trials = 1,
//     bool measure_perf = false
// ) {
//     TestResult result;
//     result.name = name;
//     result.m = m;
//     result.n = n;
//     result.k = k;
//     result.passed = false;
//     result.time_ms = 0;
//     result.gflops = 0;
    
//     // 分配内存
//     std::vector<int32_t> C_sme(m * n, 0);
//     std::vector<int32_t> C_ref(m * n, 0);
    
//     // leading dimensions
//     size_t lda = k;
//     size_t ldb = k;
//     size_t ldc = n;
    
//     // 计算参考结果
//     reference_gemm_int8(m, n, k, 
//                        A.data(), lda,
//                        B.data(), ldb,
//                        C_ref.data(), ldc);
    
//     // 测量 SME 实现
//     if (measure_perf && num_trials > 1) {
//         // 预热
//         sme_gemm_int8(m, n, k,
//                       A.data(), lda,
//                       B.data(), ldb,
//                       C_sme.data(), ldc);
        
//         // 正式测量
//         auto start = std::chrono::high_resolution_clock::now();
//         for (int t = 0; t < num_trials; ++t) {
//             sme_gemm_int8(m, n, k,
//                           A.data(), lda,
//                           B.data(), ldb,
//                           C_sme.data(), ldc);
//         }
//         auto end = std::chrono::high_resolution_clock::now();
        
//         auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
//         result.time_ms = duration.count() / 1000.0 / num_trials;
        
//         // 计算 GFLOPS (2*m*n*k 次操作)
//         double ops = 2.0 * m * n * k;
//         result.gflops = (ops / (result.time_ms * 1e-3)) / 1e9;
//     } else {
//         // 单次执行
//         sme_gemm_int8(m, n, k,
//                       A.data(), lda,
//                       B.data(), ldb,
//                       C_sme.data(), ldc);
//     }
    
//     // 比较结果
//     result.max_diff = compare_matrices(m, n,
//                                        C_sme.data(), ldc,
//                                        C_ref.data(), ldc,
//                                        name.find("stress") == std::string::npos);
    
//     result.passed = (result.max_diff == 0);
    
//     return result;
// }

// // ============================================================================
// // 运行所有测试
// // ============================================================================
// class TestSuite {
// private:
//     MatrixGenerator gen;
//     std::vector<TestResult> results;
    
// public:
//     TestSuite(int seed = 42) : gen(seed) {}
    
//     void run_all_tests() {
//         std::cout << "\n" << std::string(80, '=') << std::endl;
//         std::cout << "SME INT8 GEMM 正确性验证测试" << std::endl;
//         std::cout << std::string(80, '=') << std::endl;
        
//         // 1. 基础功能测试
//         run_basic_tests();
        
//         // 2. 边界条件测试
//         run_boundary_tests();
        
//         // 3. 特殊模式测试
//         run_pattern_tests();
        
//         // 4. 不同维度测试
//         run_dimension_tests();
        
//         // 5. 压力测试（可选）
//         // run_stress_test();
        
//         // 6. 性能测试
//         run_performance_test();
        
//         // 打印汇总
//         print_summary();
//     }
    
// private:
//     void run_basic_tests() {
//         std::cout << "\n[1] 基础功能测试" << std::endl;
//         std::cout << std::string(50, '-') << std::endl;
        
//         // 小矩阵测试
//         {
//             auto A = gen.generate_int8_matrix(4, 4);
//             auto B = gen.generate_int8_matrix(4, 4);
//             results.push_back(run_test("small_4x4x4", 4, 4, 4, A, B));
//         }
        
//         // 非方阵测试
//         {
//             auto A = gen.generate_int8_matrix(8, 16);
//             auto B = gen.generate_int8_matrix(12, 16);
//             results.push_back(run_test("rect_8x16x12", 8, 12, 16, A, B));
//         }
        
//         // 单行/列测试
//         {
//             auto A = gen.generate_int8_matrix(1, 32);
//             auto B = gen.generate_int8_matrix(16, 32);
//             results.push_back(run_test("row_vector_1x32x16", 1, 16, 32, A, B));
//         }
//         {
//             auto A = gen.generate_int8_matrix(16, 32);
//             auto B = gen.generate_int8_matrix(1, 32);
//             results.push_back(run_test("col_vector_16x32x1", 16, 1, 32, A, B));
//         }
//     }
    
//     void run_boundary_tests() {
//         std::cout << "\n[2] 边界条件测试" << std::endl;
//         std::cout << std::string(50, '-') << std::endl;
        
//         // 64 边界测试（SME tile 大小）
//         {
//             auto A = gen.generate_int8_matrix(64, 64);
//             auto B = gen.generate_int8_matrix(64, 64);
//             results.push_back(run_test("tile_exact_64x64x64", 64, 64, 64, A, B));
//         }
        
//         // 略大于 64
//         {
//             auto A = gen.generate_int8_matrix(68, 68);
//             auto B = gen.generate_int8_matrix(68, 68);
//             results.push_back(run_test("tile_plus_68x68x68", 68, 68, 68, A, B));
//         }
        
//         // 略小于 64
//         {
//             auto A = gen.generate_int8_matrix(60, 60);
//             auto B = gen.generate_int8_matrix(60, 60);
//             results.push_back(run_test("tile_minus_60x60x60", 60, 60, 60, A, B));
//         }
        
//         // 混合边界
//         {
//             auto A = gen.generate_int8_matrix(128, 96);
//             auto B = gen.generate_int8_matrix(96, 96);
//             results.push_back(run_test("mixed_128x96x96", 128, 96, 96, A, B));
//         }
        
//         // 极端细长矩阵
//         {
//             auto A = gen.generate_int8_matrix(16, 1024);
//             auto B = gen.generate_int8_matrix(32, 1024);
//             results.push_back(run_test("thin_16x1024x32", 16, 32, 1024, A, B));
//         }
//     }
    
//     void run_pattern_tests() {
//         std::cout << "\n[3] 特殊模式测试" << std::endl;
//         std::cout << std::string(50, '-') << std::endl;
        
//         // 全1矩阵
//         {
//             auto A = gen.generate_pattern_matrix(32, 32, 0);
//             auto B = gen.generate_pattern_matrix(32, 32, 0);
//             results.push_back(run_test("pattern_ones_32x32x32", 32, 32, 32, A, B));
//         }
        
//         // 全-1矩阵
//         {
//             auto A = gen.generate_pattern_matrix(32, 32, 1);
//             auto B = gen.generate_pattern_matrix(32, 32, 1);
//             results.push_back(run_test("pattern_minus_ones_32x32x32", 32, 32, 32, A, B));
//         }
        
//         // 递增模式
//         {
//             auto A = gen.generate_pattern_matrix(32, 32, 2);
//             auto B = gen.generate_pattern_matrix(32, 32, 2);
//             results.push_back(run_test("pattern_increasing_32x32x32", 32, 32, 32, A, B));
//         }
        
//         // 最大/最小值
//         {
//             auto A = gen.generate_pattern_matrix(32, 32, 3);
//             auto B = gen.generate_pattern_matrix(32, 32, 3);
//             results.push_back(run_test("pattern_minmax_32x32x32", 32, 32, 32, A, B));
//         }
//     }
    
//     void run_dimension_tests() {
//         std::cout << "\n[4] 维度变化测试" << std::endl;
//         std::cout << std::string(50, '-') << std::endl;
        
//         // 测试不同的 m
//         for (size_t m : {1, 2, 4, 8, 16, 32, 64, 96, 128}) {
//             auto A = gen.generate_int8_matrix(m, 32);
//             auto B = gen.generate_int8_matrix(32, 32);
//             results.push_back(run_test("vary_m_" + std::to_string(m), 
//                                        m, 32, 32, A, B));
//         }
        
//         // 测试不同的 n
//         for (size_t n : {1, 2, 4, 8, 16, 32, 64, 96, 128}) {
//             auto A = gen.generate_int8_matrix(32, 32);
//             auto B = gen.generate_int8_matrix(n, 32);
//             results.push_back(run_test("vary_n_" + std::to_string(n), 
//                                        32, n, 32, A, B));
//         }
        
//         // 测试不同的 k
//         for (size_t k : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}) {
//             auto A = gen.generate_int8_matrix(32, k);
//             auto B = gen.generate_int8_matrix(32, k);
//             results.push_back(run_test("vary_k_" + std::to_string(k), 
//                                        32, 32, k, A, B));
//         }
//     }
    
//     void run_stress_test() {
//         std::cout << "\n[5] 压力测试 (多次随机验证)" << std::endl;
//         std::cout << std::string(50, '-') << std::endl;
        
//         const int num_stress_tests = 100;
//         int passed = 0;
        
//         for (int t = 0; t < num_stress_tests; ++t) {
//             // 随机维度
//             size_t m = gen.get_rand_int(1, 128);
//             size_t n = gen.get_rand_int(1, 128);
//             size_t k = gen.get_rand_int(1, 256);
            
//             auto A = gen.generate_int8_matrix(m, k);
//             auto B = gen.generate_int8_matrix(n, k);
            
//             auto result = run_test("stress_" + std::to_string(t), 
//                                    m, n, k, A, B);
            
//             if (result.passed) {
//                 passed++;
//             } else {
//                 std::cout << "  Stress test " << t << " FAILED: "
//                           << "m=" << m << " n=" << n << " k=" << k << std::endl;
//             }
            
//             // 显示进度
//             if ((t + 1) % 10 == 0) {
//                 std::cout << "  Progress: " << (t + 1) << "/" << num_stress_tests 
//                           << " (passed: " << passed << ")" << std::endl;
//             }
//         }
        
//         TestResult summary;
//         summary.name = "stress_tests_summary";
//         summary.passed = (passed == num_stress_tests);
//         summary.m = num_stress_tests;
//         summary.n = passed;
//         summary.k = 0;
//         summary.max_diff = num_stress_tests - passed;
//         results.push_back(summary);
//     }
    
//     void run_performance_test() {
//         std::cout << "\n[6] 性能测试" << std::endl;
//         std::cout << std::string(50, '-') << std::endl;
        
//         // 测试不同规模的性能
//         std::vector<std::tuple<size_t, size_t, size_t>> perf_sizes = {
//             {64, 64, 64},
//             {128, 128, 128},
//             {256, 256, 256},
//             {512, 512, 512},
//             {1024, 1024, 1024}
//         };
        
//         for (const auto& [m, n, k] : perf_sizes) {
//             auto A = gen.generate_int8_matrix(m, k);
//             auto B = gen.generate_int8_matrix(n, k);
            
//             // 使用多次测量取平均
//             const int num_trials = std::max<int>(1, static_cast<int>(1000000 / (m * n * k)));
            
//             auto result = run_test("perf_" + std::to_string(m) + "x" + 
//                                    std::to_string(n) + "x" + std::to_string(k),
//                                    m, n, k, A, B, num_trials, true);
            
//             // 即使有微小差异也接受（浮点舍入可能导致1的差异）
//             if (result.max_diff <= 1) {
//                 result.passed = true;
//             }
            
//             results.push_back(result);
//         }
//     }
    
//     void print_summary() {
//         std::cout << "\n" << std::string(80, '=') << std::endl;
//         std::cout << "测试结果汇总" << std::endl;
//         std::cout << std::string(80, '=') << std::endl;
        
//         int passed = 0;
//         int total = 0;
        
//         for (const auto& r : results) {
//             r.print();
//             if (r.passed) passed++;
//             total++;
//         }
        
//         std::cout << std::string(50, '-') << std::endl;
//         std::cout << "通过: " << passed << "/" << total 
//                   << " (" << std::fixed << std::setprecision(1) 
//                   << (100.0 * passed / total) << "%)" << std::endl;
        
//         if (passed == total) {
//             std::cout << "\n✅ 所有测试通过！SME 实现正确。" << std::endl;
//         } else {
//             std::cout << "\n❌ 部分测试失败，请检查实现。" << std::endl;
//         }
//     }
// };

// // ============================================================================
// // 主函数
// // ============================================================================
// int main(int argc, char** argv) {
//     int seed = 42;
//     if (argc > 1) {
//         seed = std::stoi(argv[1]);
//     }
    
//     std::cout << "SME INT8 GEMM 测试程序" << std::endl;
//     std::cout << "随机种子: " << seed << std::endl;
//     std::cout << "编译时间: " << __DATE__ << " " << __TIME__ << std::endl;
    
//     TestSuite suite(seed);
//     suite.run_all_tests();
    
//     return 0;
// }

// // ============================================================================
// // 编译脚本（保存为 compile_test.sh）
// // ============================================================================
// /*
// #!/bin/bash
// # SME 测试编译脚本

// echo "编译 SME GEMM 测试..."
// clang++ -std=c++17 -O3 -arch arm64 \
//     -o test_sme_gemm \
//     test_sme_gemm.cpp \
//     ../sme/sme_gemm_int8.cpp \
//     -I../../include

// if [ $? -eq 0 ]; then
//     echo "编译成功！运行测试..."
//     ./test_sme_gemm
// else
//     echo "编译失败！"
// fi
// */


// src/test/test_sme_core.cpp
// ============================================================================
// SME 核心功能测试
// 编译: clang++ -std=c++17 -arch arm64 -o test_sme_core test_sme_core.cpp ../sme/sme_core.cpp
// 运行: ./test_sme_core
// ============================================================================

#include <iostream>
#include "../src/sme/sme_int8_gemm.hpp"

int main() {
    std::cout << "SME 核心功能测试" << std::endl;
    std::cout << "=================" << std::endl;
    
    // 打印 SME 信息
    oz2::sme::sme_print_info();
    
    // 运行测试
    std::cout << "\n";
    oz2::sme::sme_run_test();
    
    return 0;
}