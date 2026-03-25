// // bench_gemm_backend.cpp
// // 目的：隔离测试 Ozaki Scheme II 的 Part2（多模数 INT8 GEMM + conv）后端性能
// // 与 bench_scaling.cpp 风格保持一致，使用相同 utils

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

// int main() {//
//     const std::vector<size_t> sizes = {128, 256, 512, 1024, 2048}; //  4096
//     const unsigned S = 14;  // 固定使用论文中最有代表性的模数个数
//     const uint64_t seed_A = 0x20260312ULL;
//     const uint64_t seed_B = seed_A + 1;
//     const int warmup_iters = 3;
//     const int bench_iters  = 10;   // 根据规模可动态调整，但这里统一

//     CSVWriter csv("results/bench_gemm_backend_part2.csv");
//     csv.write_header({"size", "backend", "prepack", "time_ms", "GFLOPS", "notes"});

//     std::cout << "\n=== Ozaki Scheme II  Part2 GEMM Backend Benchmark ===\n";
//     std::cout << "S = " << S << "  (multi-moduli INT8 GEMM + conv loop)\n\n";

//     std::cout << std::left << std::setw(14) << "Size"
//               << std::setw(12) << "SCALAR"
//               << std::setw(12) << "NEON"
//               << std::setw(12) << "SME"
//               << std::setw(14) << "SME+prepack"
//               << std::setw(10) << "Best Speedup\n"
//               << std::string(74, '-') << "\n";

//     for (size_t sz : sizes) {
//         size_t m = sz, n = sz, k = sz;

//         std::vector<double> A(m * k), B(k * n);
//         makemat::randmat(m, k, A.data(), 1.0, seed_A);   // [-1,1] 范围更贴近真实
//         makemat::randmat(k, n, B.data(), 1.0, seed_B);

//         // ── Part1：量化（只做一次，不计时） ──
//         std::vector<int8_t>  A8i(S * m * k);
//         std::vector<int8_t>  B8i(S * k * n);
//         std::vector<int16_t> sftA(m), sftB(n);

//         oz2::cpu::fast::scaling_fast_fp64_parallel(
//             CublasOperation::N, CublasOperation::N,
//             m, n, k, S,
//             A.data(), k, A8i.data(), k, m*k, sftA.data(),
//             B.data(), n, B8i.data(), k, k*n, sftB.data(),
//             S - 2, false, false
//         );   // table_idx = S-2 （假设你的 table 从 2 开始）

//         // ── 为 SME_PREPACK 准备一次性的 packed B ──
//         std::vector<int8_t> cached_B_packed(S * k * n);
//         cpu::sme::prepare_B_packed(S, n, k, B8i.data(), cached_B_packed.data());

//         // 工作缓冲区（每个后端复用）
//         std::vector<int32_t> C32i(m * n);
//         std::vector<int8_t>  C8i_dummy(S * m * n);   // 不需要真的存，只占位
//         std::vector<int8_t>  packA_buf(m * k);
//         std::vector<int8_t>  packB_buf(k * n);

//         auto run_backend = [&](oz2::cpu::GemmBackend be, bool use_prepack) -> double {
//             Timer t;
//             double total_sec = 0.0;

//             if (sz > 512 && be == SCALAR) continue;

//             for (int w = 0; w < warmup_iters; ++w) {
//                 for (unsigned i = 0; i < S; ++i) {
//                     const int8_t* Ai = A8i.data() + i * m * k;
//                     const int8_t* Bi = use_prepack ?
//                         cached_B_packed.data() + i * k * n :
//                         B8i.data() + i * k * n;
//                     int8_t* Ci_dummy = C8i_dummy.data() + i * m * n;

//                     std::fill(C32i.begin(), C32i.end(), 0);

//                     if (be == oz2::cpu::GemmBackend::SCALAR) {
//                         // 标量实现（作为底线）
//                         for (size_t r = 0; r < m; ++r) {
//                             for (size_t c = 0; c < n; ++c) {
//                                 int32_t acc = 0;
//                                 for (size_t t = 0; t < k; ++t) {
//                                     acc += (int32_t)Ai[r*k + t] * (int32_t)Bi[c*k + t];
//                                 }
//                                 C32i[r*n + c] = acc;
//                             }
//                         }
//                     } else if (be == oz2::cpu::GemmBackend::NEON) {
//                         // 假设你有这个函数
//                         gemm_int8_neon(m, n, k, Ai, Bi, C32i.data());
//                     } else if (be == oz2::cpu::GemmBackend::SME) {
//                         if (use_prepack) {
//                             cpu::sme::gemm_int8_os2_prepack(
//                                 m, n, k, Ai,
//                                 Bi,  // 这里已经是 packed 的 slice
//                                 C32i.data(), packA_buf.data());
//                         } else {
//                             cpu::sme::gemm_int8_os2(
//                                 m, n, k, Ai, Bi,
//                                 C32i.data(), packA_buf.data(), packB_buf.data());
//                         }
//                     } else {
//                         continue; // 不支持的后端跳过
//                     }

//                     // conv（即使结果不用，也要模拟真实流程开销）
//                     oz2::cpu::conv32i_2_8i_cpu(i, m*n, C32i.data(), Ci_dummy);
//                 }
//             }

//             // 正式计时
//             t.start();
//             for (int it = 0; it < bench_iters; ++it) {
//                 // 与 warmup 内完全相同循环
//                 for (unsigned i = 0; i < S; ++i) {
//                       const int8_t* Ai = A8i.data() + i * m * k;
//                     const int8_t* Bi = use_prepack ?
//                         cached_B_packed.data() + i * k * n :
//                         B8i.data() + i * k * n;
//                     int8_t* Ci_dummy = C8i_dummy.data() + i * m * n;

//                     std::fill(C32i.begin(), C32i.end(), 0);

//                     if (be == oz2::cpu::GemmBackend::SCALAR) {
//                         // 标量实现（作为底线）
//                         for (size_t r = 0; r < m; ++r) {
//                             for (size_t c = 0; c < n; ++c) {
//                                 int32_t acc = 0;
//                                 for (size_t t = 0; t < k; ++t) {
//                                     acc += (int32_t)Ai[r*k + t] * (int32_t)Bi[c*k + t];
//                                 }
//                                 C32i[r*n + c] = acc;
//                             }
//                         }
//                     } else if (be == oz2::cpu::GemmBackend::NEON) {
//                         // 假设你有这个函数
//                         gemm_int8_neon(m, n, k, Ai, Bi, C32i.data());
//                     } else if (be == oz2::cpu::GemmBackend::SME) {
//                         if (use_prepack) {
//                             cpu::sme::gemm_int8_os2_prepack(
//                                 m, n, k, Ai,
//                                 Bi,  // 这里已经是 packed 的 slice
//                                 C32i.data(), packA_buf.data());
//                         } else {
//                             cpu::sme::gemm_int8_os2(
//                                 m, n, k, Ai, Bi,
//                                 C32i.data(), packA_buf.data(), packB_buf.data());
//                         }
//                     } else {
//                         continue; // 不支持的后端跳过
//                     }

//                     // conv（即使结果不用，也要模拟真实流程开销）
//                     oz2::cpu::conv32i_2_8i_cpu(i, m*n, C32i.data(), Ci_dummy);
//                 }
//             }
//             total_sec = t.stop();

//             return total_sec * 1000.0 / bench_iters;  // ms/iter
//         };

//         double ms_scalar    = run_backend(oz2::cpu::GemmBackend::SCALAR, false);
//         double ms_neon      = run_backend(oz2::cpu::GemmBackend::NEON,   false);
//         double ms_sme       = run_backend(oz2::cpu::GemmBackend::SME,    false);
//         double ms_sme_pre   = run_backend(oz2::cpu::GemmBackend::SME,    true);

//         double best_ms = std::min({ms_neon, ms_sme, ms_sme_pre});
//         double speedup = ms_scalar / (best_ms + 1e-9);  // 避免除零

//         // 输出到控制台（对齐格式）
//         char label[32];
//         snprintf(label, sizeof(label), "%zux%zux%zu", m, n, k);
//         std::cout << std::fixed << std::setprecision(3)
//                   << std::setw(14) << label
//                   << std::setw(12) << ms_scalar
//                   << std::setw(12) << ms_neon
//                   << std::setw(12) << ms_sme
//                   << std::setw(12) << ms_sme_pre
//                   << std::setw(9)  << speedup << "×\n";

//         // 写入 CSV（可后续分析）
//         std::string notes = (sz <= 512) ? "warm" : "";
//         auto write = [&](const char* bk, double ms, bool prepack) {
//             double ops = 2.0 * m * n * k * S;  // 每个 GEMM 2mnk，S 次
//             double gflops = ops / (ms * 1e-3) / 1e9;
//             csv.write_row({std::to_string(sz), bk, prepack?"yes":"no",
//                            std::to_string(ms), std::to_string(gflops), notes});
//         };

//         write("SCALAR",    ms_scalar,  false);
//         write("NEON",      ms_neon,    false);
//         write("SME",       ms_sme,     false);
//         write("SME_PREPACK", ms_sme_pre, true);
//     }

//     std::cout << "\nResults saved to results/bench_gemm_backend_part2.csv\n";
//     return 0;
// }



// bench_gemm_backend.cpp
// 目的：隔离测试 Ozaki Scheme II 的 Part2（多模数 INT8 GEMM + conv）后端性能
// 与 bench_scaling.cpp 风格保持一致，使用相同 utils

#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <filesystem>
#include <system_error>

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

int main() {
    // ==================== 安全创建输出目录 ====================
    std::error_code ec;
    std::filesystem::create_directories("results", ec);
    if (ec) {
        std::cerr << "错误：无法创建目录 'results'：" << ec.message() << std::endl;
        return 1;
    }

    // ==================== 生成线程安全的时间戳 ====================
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf;
#if defined(_WIN32)
    if (gmtime_s(&tm_buf, &t) != 0) {
        std::cerr << "错误：gmtime_s 失败" << std::endl;
        return 1;
    }
#else
    if (gmtime_r(&t, &tm_buf) == nullptr) {
        std::cerr << "错误：gmtime_r 失败" << std::endl;
        return 1;
    }
#endif

    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    std::string timestamp = oss.str();

    // ==================== 构建带时间戳的文件路径 ====================
    std::filesystem::path filepath = "results";
    filepath /= "bench_gemm_backend_part2_" + timestamp + ".csv";
    std::string filename = filepath.string();

    // ==================== 创建 CSV 写入器（带异常捕获） ====================
    CSVWriter csv(filename);
    try {
        csv.write_header({"size", "backend", "prepack", "time_ms", "GFLOPS", "notes"});
    } catch (const std::exception& e) {
        std::cerr << "错误：无法写入 CSV 文件头：" << e.what() << std::endl;
        return 1;
    }

    // ==================== 基准测试参数 ====================
    const std::vector<size_t> sizes = {128, 256, 512, 1024, 2048, 4096}; //  
    const unsigned S = 16;  // 固定使用论文中最有代表性的模数个数
    const uint64_t seed_A = 0x20260312ULL;
    const uint64_t seed_B = seed_A + 1;
    const int warmup_iters = 3;
    const int bench_iters  = 10;   // 根据规模可动态调整，但这里统一

    std::cout << "\n=== Ozaki Scheme II  Part2 GEMM Backend Benchmark ===\n";
    std::cout << "S = " << S << "  (multi-moduli INT8 GEMM + conv loop)\n\n";

    std::cout << std::left << std::setw(14) << "Size"
              << std::setw(12) << "SCALAR"
              << std::setw(12) << "NEON"
              << std::setw(12) << "SME"
              << std::setw(14) << "SME+prepack"
              << std::setw(10) << "Best Speedup\n"
              << std::string(74, '-') << "\n";

    for (size_t sz : sizes) {
        size_t m = sz, n = sz, k = sz;

        std::vector<double> A(m * k), B(k * n);
        makemat::randmat(m, k, A.data(), 1.0, seed_A);   // [-1,1] 范围更贴近真实
        makemat::randmat(k, n, B.data(), 1.0, seed_B);

        // ── Part1：量化（只做一次，不计时） ──
        std::vector<int8_t>  A8i(S * m * k);
        std::vector<int8_t>  B8i(S * k * n);
        std::vector<int16_t> sftA(m), sftB(n);

        oz2::cpu::fast::scaling_fast_fp64_parallel(
            CublasOperation::N, CublasOperation::N,
            m, n, k, S,
            A.data(), k, A8i.data(), k, m*k, sftA.data(),
            B.data(), n, B8i.data(), k, k*n, sftB.data(),
            S - 2, false, false
        );   // table_idx = S-2 （假设你的 table 从 2 开始）

        // ── 为 SME_PREPACK 准备一次性的 packed B ──
        std::vector<int8_t> cached_B_packed(S * k * n);
        cpu::sme::prepare_B_packed(S, n, k, B8i.data(), cached_B_packed.data());

        // 工作缓冲区（每个后端复用）
        std::vector<int32_t> C32i(m * n);
        std::vector<int8_t>  C8i_dummy(S * m * n);   // 不需要真的存，只占位
        std::vector<int8_t>  packA_buf(m * k);
        std::vector<int8_t>  packB_buf(k * n);

        auto run_backend = [&](oz2::cpu::GemmBackend be, bool use_prepack) -> double {
            Timer t;
            double total_sec = 0.0;

            if (sz > 512 && be == oz2::cpu::GemmBackend::SCALAR) return 0.0;//std::numeric_limits<double>::max();

            for (int w = 0; w < warmup_iters; ++w) {
                for (unsigned i = 0; i < S; ++i) {
                    const int8_t* Ai = A8i.data() + i * m * k;
                    const int8_t* Bi = use_prepack ?
                        cached_B_packed.data() + i * k * n :
                        B8i.data() + i * k * n;
                    int8_t* Ci_dummy = C8i_dummy.data() + i * m * n;

                    std::fill(C32i.begin(), C32i.end(), 0);

                    if (be == oz2::cpu::GemmBackend::SCALAR) {
                        // 标量实现（作为底线）
                        for (size_t r = 0; r < m; ++r) {
                            for (size_t c = 0; c < n; ++c) {
                                int32_t acc = 0;
                                for (size_t t_ = 0; t_ < k; ++t_) {
                                    acc += (int32_t)Ai[r*k + t_] * (int32_t)Bi[c*k + t_];
                                }
                                C32i[r*n + c] = acc;
                            }
                        }
                    } else if (be == oz2::cpu::GemmBackend::NEON) {
                       
                        gemm_int8_neon(m, n, k, Ai, Bi, C32i.data());
                    } else if (be == oz2::cpu::GemmBackend::SME) {
                        if (use_prepack) {
                            cpu::sme::gemm_int8_os2_prepack(
                                m, n, k, Ai,
                                Bi,  // 这里已经是 packed 的 slice
                                C32i.data(), packA_buf.data());
                        } else {
                            cpu::sme::gemm_int8_os2(
                                m, n, k, Ai, Bi,
                                C32i.data(), packA_buf.data(), packB_buf.data());
                        }
                    } else {
                        continue; // 不支持的后端跳过
                    }

                    // conv（即使结果不用，也要模拟真实流程开销）
                    oz2::cpu::conv32i_2_8i_cpu(i, m*n, C32i.data(), Ci_dummy);
                }
            }

            // 正式计时
            t.start();
            for (int it = 0; it < bench_iters; ++it) {
                // 与 warmup 内完全相同循环
                for (unsigned i = 0; i < S; ++i) {
                    const int8_t* Ai = A8i.data() + i * m * k;
                    const int8_t* Bi = use_prepack ?
                        cached_B_packed.data() + i * k * n :
                        B8i.data() + i * k * n;
                    int8_t* Ci_dummy = C8i_dummy.data() + i * m * n;

                    std::fill(C32i.begin(), C32i.end(), 0);

                    if (be == oz2::cpu::GemmBackend::SCALAR) {
                        for (size_t r = 0; r < m; ++r) {
                            for (size_t c = 0; c < n; ++c) {
                                int32_t acc = 0;
                                for (size_t t_ = 0; t_ < k; ++t_) {
                                    acc += (int32_t)Ai[r*k + t_] * (int32_t)Bi[c*k + t_];
                                }
                                C32i[r*n + c] = acc;
                            }
                        }
                    } else if (be == oz2::cpu::GemmBackend::NEON) {
                        gemm_int8_neon(m, n, k, Ai, Bi, C32i.data());
                    } else if (be == oz2::cpu::GemmBackend::SME) {
                        if (use_prepack) {
                            cpu::sme::gemm_int8_os2_prepack(
                                m, n, k, Ai,
                                Bi,
                                C32i.data(), packA_buf.data());
                        } else {
                            cpu::sme::gemm_int8_os2(
                                m, n, k, Ai, Bi,
                                C32i.data(), packA_buf.data(), packB_buf.data());
                        }
                    } else {
                        continue;
                    }

                    oz2::cpu::conv32i_2_8i_cpu(i, m*n, C32i.data(), Ci_dummy);
                }
            }
            total_sec = t.stop();

            return total_sec * 1000.0 / bench_iters;  // ms/iter
        };

        double ms_scalar    = run_backend(oz2::cpu::GemmBackend::SCALAR, false);
        double ms_neon      = run_backend(oz2::cpu::GemmBackend::NEON,   false);
        double ms_sme       = run_backend(oz2::cpu::GemmBackend::SME,    false);
        double ms_sme_pre   = run_backend(oz2::cpu::GemmBackend::SME,    true);

        double best_ms = std::min({ms_neon, ms_sme, ms_sme_pre});
        double speedup = ms_scalar / (best_ms + 1e-9);  // 避免除零

        // 输出到控制台（对齐格式）
        char label[32];
        snprintf(label, sizeof(label), "%zux%zux%zu", m, n, k);
        std::cout << std::fixed << std::setprecision(3)
                  << std::setw(14) << label
                  << std::setw(12) << ms_scalar
                  << std::setw(12) << ms_neon
                  << std::setw(12) << ms_sme
                  << std::setw(12) << ms_sme_pre
                  << std::setw(9)  << speedup << "×\n";

        // 写入 CSV（可后续分析）
        std::string notes = (sz <= 512) ? "warm" : "";
        auto write = [&](const char* bk, double ms, bool prepack) {
            double ops = 2.0 * m * n * k;  // 每个 GEMM 2mnk，S 次
            double gflops = ops / (ms * 1e-3) / 1e9;
            try {
                csv.write_row({std::to_string(sz), bk, prepack?"yes":"no",
                               std::to_string(ms), std::to_string(gflops), notes});
            } catch (const std::exception& e) {
                std::cerr << "警告：写入 CSV 行失败：" << e.what() << std::endl;
            }
        };

        write("SCALAR",    ms_scalar,  false);
        write("NEON",      ms_neon,    false);
        write("SME",       ms_sme,     false);
        write("SME_PREPACK", ms_sme_pre, true);
    }

    std::cout << "\n结果已保存至: " << filename << "\n";
    return 0;
}