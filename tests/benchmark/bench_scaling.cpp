#include <iostream>
#include <vector>
#include <string>
#include <cstddef>
#include <cstdint>

#include "../utils/make_matrix.hpp"
#include "../utils/timer.hpp"
#include "../utils/csv_writer.hpp"

#include "../../include/cpu/cpu_scaling_fast.hpp"
#include "../../include/cpu/cpu_scaling_fast_parallel.hpp"
#include "../../include/cpu/cpu_scaling_accu.hpp"
#include "../../include/cpu/cpu_scaling_accu_parallel.hpp"

int main()
{
    const std::vector<size_t> sizes = {64, 128, 256, 512, 1024, 2048, 4096};
    const std::vector<unsigned> moduli_list = {2, 4, 6, 8, 12, 16, 18};
    const int iterations = 50;
    const uint64_t seed = 123456ULL;

    CSVWriter csv("results/bench_scaling.csv");
    csv.write_header({"size", "moduli", "mode", "parallel", "time_ms", "GFLOPS"});

    for (size_t sz : sizes)
    {
        for (unsigned S : moduli_list)
        {
            const size_t m = sz, n = sz, k = sz;
            const unsigned table_idx = S - 2;

            std::vector<double> A(m * k), B(k * n);
            makemat::randmat(m, k, A.data(), 0.5, seed);
            makemat::randmat(k, n, B.data(), 0.5, seed + 1);

            const size_t sA = m * k;
            const size_t sB = n * k;

            // ====================== 公共缓冲区 ======================
            std::vector<int8_t>  A8i(S * sA);
            std::vector<int8_t>  B8i(S * sB);
            std::vector<int16_t> sftA(m), sftB(n);

            // accu 模式专用缓冲区
            std::vector<int8_t>  A8i_high(S * sA);
            std::vector<int8_t>  B8i_high(S * sB);
            std::vector<int32_t> C32i_tmp(m * n);   // 临时矩阵乘结果

            // ====================== fast sequential ======================
            {
                Timer t; t.start();
                for (int i = 0; i < iterations; ++i) {
                    oz2::cpu::fast::scaling_fast_fp64(
                        oz2::CublasOperation::N, oz2::CublasOperation::N,
                        m, n, k, S,
                        A.data(), k, A8i.data(), k, sA, sftA.data(),
                        B.data(), n, B8i.data(), k, sB, sftB.data(),
                        table_idx, false, false);
                }
                double ms = t.stop() * 1000.0 / iterations;
                double gflops = 2.0 * m * k * S / (ms * 1e-3) / 1e9;
                csv.write_row({std::to_string(sz), std::to_string(S), "fast", "seq", std::to_string(ms), std::to_string(gflops)});
            }

            // ====================== fast parallel ======================
            {
                Timer t; t.start();
                for (int i = 0; i < iterations; ++i) {
                    oz2::cpu::fast::scaling_fast_fp64_parallel(
                        oz2::CublasOperation::N, oz2::CublasOperation::N,
                        m, n, k, S,
                        A.data(), k, A8i.data(), k, sA, sftA.data(),
                        B.data(), n, B8i.data(), k, sB, sftB.data(),
                        table_idx, false, false);
                }
                double ms = t.stop() * 1000.0 / iterations;
                double gflops = 2.0 * m * k * S / (ms * 1e-3) / 1e9;
                csv.write_row({std::to_string(sz), std::to_string(S), "fast", "par", std::to_string(ms), std::to_string(gflops)});
            }

            // ====================== accu sequential ======================
            {
                Timer t; t.start();
                for (int i = 0; i < iterations; ++i) {
                    oz2::cpu::accu::scaling_accu_fp64(
                        oz2::CublasOperation::N, oz2::CublasOperation::N,
                        m, n, k, S,
                        A.data(), k,
                        A8i.data(), A8i_high.data(), k, sA, sftA.data(),
                        B.data(), n,
                        B8i.data(), B8i_high.data(), k, sB, sftB.data(),
                        C32i_tmp.data(), m,          // ldc32i = m（行主序）
                        table_idx, false, false);
                }
                double ms = t.stop() * 1000.0 / iterations;
                double gflops = 2.0 * m * k * S / (ms * 1e-3) / 1e9;
                csv.write_row({std::to_string(sz), std::to_string(S), "accu", "seq", std::to_string(ms), std::to_string(gflops)});
            }

            // ====================== accu parallel ======================
            {
                Timer t; t.start();
                for (int i = 0; i < iterations; ++i) {
                    oz2::cpu::accu::scaling_accu_fp64_parallel(
                        oz2::CublasOperation::N, oz2::CublasOperation::N,
                        m, n, k, S,
                        A.data(), k,
                        A8i.data(), A8i_high.data(), k, sA, sftA.data(),
                        B.data(), n,
                        B8i.data(), B8i_high.data(), k, sB, sftB.data(),
                        C32i_tmp.data(), m,
                        table_idx, false, false);
                }
                double ms = t.stop() * 1000.0 / iterations;
                double gflops = 2.0 * m * k * S / (ms * 1e-3) / 1e9;
                csv.write_row({std::to_string(sz), std::to_string(S), "accu", "par", std::to_string(ms), std::to_string(gflops)});
            }
        }
    }

    std::cout << "[bench_scaling] Completed → results/bench_scaling.csv\n";
    return 0;
}