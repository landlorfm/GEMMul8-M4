// #include <iostream>
// #include <vector>
// #include <string>
// #include <iomanip>
// #include <algorithm>
// #include <cmath>

// #include "../utils/make_matrix.hpp"
// #include "../utils/timer.hpp"
// #include "../utils/csv_writer.hpp"

// #include "../../include/common/ozaki_traits.hpp"
// #include "../../include/cpu/cpu_scaling_fast_parallel.hpp"
// #include "../../include/cpu/cpu_gemm_os2_final.hpp"     //  GemmBackend 枚举
// #include "../../include/cpu/cpu_conv32i_2_8i.hpp"       // conv32i_2_8i_cpu 

// #include "../../include/sme/sme_gemm_os2.hpp"           // oz2::cpu::sme::gemm_int8_os2 / gemm_int8_os2_prepack / prepare_B_packed
// #include "../../include/neon/gemm_neon_int8.hpp"

// using namespace oz2;
// using namespace oz2::cpu;

// int main() {
//     // 论文常用测试规模
//     const std::vector<size_t> sizes = {256, 512, 1024, 2048, 4096 };
//     // Ozaki 模数数量 (S)，通常 S=14 对应双精度，S=7 对应单精度
//     const unsigned S = 16; 
//     const int warmup_iters = 2;
//     const int bench_iters  = 10;

//     // 实验对比的版本
//     struct KernelInfo {
//         sme::SmeKernelVersion ver;
//         std::string name;
//     };
//     std::vector<KernelInfo> kernels = {
//         { sme::SmeKernelVersion::V1_16x16,  "SME_16x16" },
//         { sme::SmeKernelVersion::V2_16x32,  "SME_16x32" },
//         { sme::SmeKernelVersion::V3_16x64,  "SME_16x64 (Proposed)" }
//     };

//     CSVWriter csv("results/sme_ablation_results.csv");
//     csv.write_header({"Size", "Kernel", "Mode", "Time_ms", "GFLOPS", "Speedup_vs_16x16"});

//     std::cout << "==========================================================\n";
//     std::cout << "  Ozaki Scheme II: SME Kernel Ablation Study (M4 Chip)    \n";
//     std::cout << "  Moduli Count S = " << S << "\n";
//     std::cout << "==========================================================\n";

//     for (size_t sz : sizes) {
//         size_t m = sz, n = sz, k = sz;
        
//         // 1. 数据准备
//         std::vector<double> A_raw(m * k), B_raw(k * n);
//         makemat::randmat(m, k, A_raw.data(), 1.0, 1234);
//         makemat::randmat(k, n, B_raw.data(), 1.0, 5678);

//         // 模拟量化后的多模数矩阵 [S][M][K]
//         std::vector<int8_t> A8i(S * m * k);
//         std::vector<int8_t> B8i(S * k * n);
//         std::fill(A8i.begin(), A8i.end(), 1); // 填充示例数据
//         std::fill(B8i.begin(), B8i.end(), 1);

//         // 辅助缓冲区
//         std::vector<int32_t> C32i(m * n);
//         std::vector<int8_t>  C8i_dummy(S * m * n);
//         std::vector<int8_t>  packA_buf(m * k);
//         std::vector<int8_t>  packB_buf(k * n * 2); // 预留足够空间给大 Tile

//         std::cout << "\n[Matrix Size: " << sz << "x" << sz << "]\n";
//         std::cout << std::left << std::setw(20) << "Kernel Config" 
//                   << std::setw(15) << "Standard(ms)" 
//                   << std::setw(15) << "Prepack(ms)" 
//                   << "GFLOPS (Prepack)\n";
//         std::cout << std::string(65, '-') << "\n";

//         double base_ms = 0.0;

//         for (const auto& k_info : kernels) {
//             // --- 针对当前版本预打包 B ---
//             std::vector<int8_t> B_packed(S * k * n);
//             sme::prepare_B_packed_experimental(S, n, k, B8i.data(), B_packed.data(), k_info.ver);

//             // --- 核心测试 Lambda ---
//             auto run_test = [&](bool use_prepack) {
//                 Timer t;
//                 for (int w = 0; w < warmup_iters; ++w) {
//                     for (unsigned i = 0; i < S; ++i) {
//                         const int8_t* Ai = A8i.data() + i * m * k;
//                         const int8_t* Bi = use_prepack ? B_packed.data() + i * k * n : B8i.data() + i * k * n;
                        
//                         if (use_prepack) {
//                             sme::gemm_int8_os2_prepack_experimental(m, n, k, Ai, Bi, C32i.data(), packA_buf.data(), k_info.ver);
//                         } else {
//                             sme::gemm_int8_experimental(m, n, k, Ai, Bi, C32i.data(), packA_buf.data(), packB_buf.data(), k_info.ver);
//                         }
//                         oz2::cpu::conv32i_2_8i_cpu(i, m * n, C32i.data(), C8i_dummy.data() + i * m * n);
//                     }
//                 }

//                 t.start();
//                 for (int it = 0; it < bench_iters; ++it) {
//                     for (unsigned i = 0; i < S; ++i) {
//                         const int8_t* Ai = A8i.data() + i * m * k;
//                         const int8_t* Bi = use_prepack ? B_packed.data() + i * k * n : B8i.data() + i * k * n;
//                         if (use_prepack)
//                             sme::gemm_int8_os2_prepack_experimental(m, n, k, Ai, Bi, C32i.data(), packA_buf.data(), k_info.ver);
//                         else
//                             sme::gemm_int8_experimental(m, n, k, Ai, Bi, C32i.data(), packA_buf.data(), packB_buf.data(), k_info.ver);
                        
//                         oz2::cpu::conv32i_2_8i_cpu(i, m * n, C32i.data(), C8i_dummy.data() + i * m * n);
//                     }
//                 }
//                 return t.stop() * 1000.0 / bench_iters;
//             };

//             double ms_std = run_test(false);
//             double ms_pre = run_test(true);
//             if (k_info.ver == sme::SmeKernelVersion::V1_16x16) base_ms = ms_pre;

//             double gflops = (2.0 * m * n * k * S) / (ms_pre * 1e-3) / 1e9;
//             double speedup = base_ms / ms_pre;

//             // 打印结果
//             std::cout << std::left << std::setw(20) << k_info.name 
//                       << std::fixed << std::setprecision(2)
//                       << std::setw(15) << ms_std 
//                       << std::setw(15) << ms_pre 
//                       << gflops << "\n";

//             // 写入 CSV
//             csv.write_row({std::to_string(sz), k_info.name, "Standard", std::to_string(ms_std),  std::to_string(gflops), "N/A"});
//             csv.write_row({std::to_string(sz), k_info.name, "Prepack", std::to_string(ms_pre), std::to_string(gflops), std::to_string(speedup)});
//         }
//     }

//     std::cout << "\nBenchmark complete. Results saved to results/sme_ablation_results.csv\n";
//     return 0;
// }


#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <sstream>      // for stringstream
#include <chrono>       // for current timestamp

#include "../utils/make_matrix.hpp"
#include "../utils/timer.hpp"
#include "../utils/csv_writer.hpp"

#include "../../include/common/ozaki_traits.hpp"
#include "../../include/cpu/cpu_scaling_fast_parallel.hpp"
#include "../../include/cpu/cpu_gemm_os2_final.hpp"     //  GemmBackend 枚举
#include "../../include/cpu/cpu_conv32i_2_8i.hpp"       // conv32i_2_8i_cpu 

#include "../../include/sme/sme_gemm_os2.hpp"           // oz2::cpu::sme::gemm_int8_os2 / gemm_int8_os2_prepack / prepare_B_packed
#include "../../include/neon/gemm_neon_int8.hpp"

using namespace oz2;
using namespace oz2::cpu;

// 获取当前时间戳字符串: YYYYMMDD_HHMMSS
std::string get_timestamp() {
    auto now = std::chrono::system_clock::now();
    auto time_t_now = std::chrono::system_clock::to_time_t(now);
    std::tm local_tm = *std::localtime(&time_t_now);
    
    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y%m%d_%H%M%S");
    return oss.str();
}

int main() {
    // 论文常用测试规模
    const std::vector<size_t> sizes = {256, 512, 1024, 2048, 4096, 8192, 16384 };
    // Ozaki 模数数量 (S)，通常 S=14 对应双精度，S=7 对应单精度
    const unsigned S = 16; 
    const int warmup_iters = 2;
    const int bench_iters  = 10;

    // 生成带时间戳的文件名
    std::string timestamp = get_timestamp();
    std::string csv_filename = "results/sme_ablation_results_" + timestamp + ".csv";

    // 实验对比的版本
    struct KernelInfo {
        sme::SmeKernelVersion ver;
        std::string name;
    };
    std::vector<KernelInfo> kernels = {
        { sme::SmeKernelVersion::V1_16x16,  "SME_16x16" },
        { sme::SmeKernelVersion::V2_16x32,  "SME_16x32" },
        { sme::SmeKernelVersion::V3_16x64,  "SME_16x64 (Proposed)" }
    };

    CSVWriter csv(csv_filename);
    csv.write_header({"Size", "Kernel", "Mode", "Time_ms", "GFLOPS", "Speedup_vs_16x16"});

    std::cout << "==========================================================\n";
    std::cout << "  Ozaki Scheme II: SME Kernel Ablation Study (M4 Chip)    \n";
    std::cout << "  Moduli Count S = " << S << "\n";
    std::cout << "  Output File: " << csv_filename << "\n";
    std::cout << "==========================================================\n";

    for (size_t sz : sizes) {
        size_t m = sz, n = sz, k = sz;
        
        // 1. 数据准备
        std::vector<double> A_raw(m * k), B_raw(k * n);
        makemat::randmat(m, k, A_raw.data(), 1.0, 1234);
        makemat::randmat(k, n, B_raw.data(), 1.0, 5678);

        // 模拟量化后的多模数矩阵 [S][M][K]
        std::vector<int8_t> A8i(S * m * k);
        std::vector<int8_t> B8i(S * k * n);
        std::fill(A8i.begin(), A8i.end(), 1); // 填充示例数据
        std::fill(B8i.begin(), B8i.end(), 1);

        // 辅助缓冲区
        std::vector<int32_t> C32i(m * n);
        std::vector<int8_t>  C8i_dummy(S * m * n);
        std::vector<int8_t>  packA_buf(m * k);
        std::vector<int8_t>  packB_buf(k * n * 2); // 预留足够空间给大 Tile

        std::cout << "\n[Matrix Size: " << sz << "x" << sz << "]\n";
        std::cout << std::left << std::setw(20) << "Kernel Config" 
                  << std::setw(15) << "Standard(ms)" 
                  << std::setw(15) << "Prepack(ms)" 
                  << "GFLOPS (Prepack)\n";
        std::cout << std::string(65, '-') << "\n";

        double base_ms = 0.0;

        for (const auto& k_info : kernels) {
            // --- 针对当前版本预打包 B ---
            std::vector<int8_t> B_packed(S * k * n);
            sme::prepare_B_packed_experimental(S, n, k, B8i.data(), B_packed.data(), k_info.ver);

            // --- 核心测试 Lambda ---
            auto run_test = [&](bool use_prepack) {
                Timer t;
                for (int w = 0; w < warmup_iters; ++w) {
                    for (unsigned i = 0; i < S; ++i) {
                        const int8_t* Ai = A8i.data() + i * m * k;
                        const int8_t* Bi = use_prepack ? B_packed.data() + i * k * n : B8i.data() + i * k * n;
                        
                        if (use_prepack) {
                            sme::gemm_int8_os2_prepack_experimental(m, n, k, Ai, Bi, C32i.data(), packA_buf.data(), k_info.ver);
                        } else {
                            sme::gemm_int8_experimental(m, n, k, Ai, Bi, C32i.data(), packA_buf.data(), packB_buf.data(), k_info.ver);
                        }
                       // oz2::cpu::conv32i_2_8i_cpu(i, m * n, C32i.data(), C8i_dummy.data() + i * m * n);
                    }
                }

                t.start();
                for (int it = 0; it < bench_iters; ++it) {
                    for (unsigned i = 0; i < S; ++i) {
                        const int8_t* Ai = A8i.data() + i * m * k;
                        const int8_t* Bi = use_prepack ? B_packed.data() + i * k * n : B8i.data() + i * k * n;
                        if (use_prepack)
                            sme::gemm_int8_os2_prepack_experimental(m, n, k, Ai, Bi, C32i.data(), packA_buf.data(), k_info.ver);
                        else
                            sme::gemm_int8_experimental(m, n, k, Ai, Bi, C32i.data(), packA_buf.data(), packB_buf.data(), k_info.ver);
                        
                        //oz2::cpu::conv32i_2_8i_cpu(i, m * n, C32i.data(), C8i_dummy.data() + i * m * n);
                    }
                }
                return t.stop() * 1000.0 / bench_iters;
            };

            double ms_std = run_test(false);
            double ms_pre = run_test(true);
            if (k_info.ver == sme::SmeKernelVersion::V1_16x16) base_ms = ms_pre;

            double gflops = (2.0 * m * n * k * S) / (ms_pre * 1e-3) / 1e9;
            double speedup = base_ms / ms_pre;

            // 打印结果
            std::cout << std::left << std::setw(20) << k_info.name 
                      << std::fixed << std::setprecision(2)
                      << std::setw(15) << ms_std 
                      << std::setw(15) << ms_pre 
                      << gflops << "\n";

            // 写入 CSV
            csv.write_row({std::to_string(sz), k_info.name, "Standard", std::to_string(ms_std),  std::to_string(gflops), "N/A"});
            csv.write_row({std::to_string(sz), k_info.name, "Prepack", std::to_string(ms_pre), std::to_string(gflops), std::to_string(speedup)});
        }
    }

    std::cout << "\nBenchmark complete. Results saved to " << csv_filename << "\n";
    return 0;
}