#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <numeric>

#include "../utils/make_matrix.hpp"
#include "../utils/timer.hpp"
#include "../utils/csv_writer.hpp"
#include "../utils/eval.hpp"
#include "../utils/getWatt.hpp"

#include "../../include/cpu/cpu_gemm_os2_final.hpp"
// #include "../../include/sme/sme_gemm_os2.hpp"

// ── 格式化工具 ────────────────────────────────────────────────────────
// std::to_string 用 %f（固定6位小数），1e-14 会变成 "0.000000"
// 这里统一用科学计数法
static std::string fmt_f(double v, int prec = 6)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return buf;
}
static std::string fmt_e(double v, int prec = 6)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*e", prec, v);
    return buf;
}

// ── 误差计算 ──────────────────────────────────────────────────────────
static std::pair<double, double> compute_errors(
    size_t m, size_t n,
    const double* C,
    const double* C1_ref,
    const double* C2_ref)
{
    const size_t total = m * n;
    std::vector<double> rel_errs(total);

    for (size_t i = 0; i < total; ++i)
    {
        double ref = C1_ref[i] + C2_ref[i];
        double err = std::abs(C[i] - ref);
        rel_errs[i] = (std::abs(ref) > 1e-300) ? (err / std::abs(ref)) : err;
    }

    double max_err = *std::max_element(rel_errs.begin(), rel_errs.end());

    std::vector<double> sorted = rel_errs;
    std::nth_element(sorted.begin(), sorted.begin() + total / 2, sorted.end());
    double med_err = sorted[total / 2];

    return {max_err, med_err};
}

int main()
{
    const std::vector<double>   phi_list   = {0.5, 1.0, 2.0, 3.0};
    const std::vector<size_t>   size_list  = {128, 256, 512, 1024, 2048, 4096};
    const int      iterations  = 50;
    const uint64_t seed        = 0x20250311ULL;
    const unsigned num_moduli  = 16;
    const bool     parallel    = true;
    oz2::cpu::GemmBackend backend = oz2::cpu::GemmBackend::SME_PREPACK_B;

    CSVWriter csv_time("results/oz2_results_d_time_sme_optimal.csv");
    CSVWriter csv_watt("results/oz2_results_d_watt_sme_optimal.csv");

    csv_time.write_header({"phi","m","n","k","function",
                           "relerr_max","relerr_med",
                           "GFLOPS","total_time_ms"});
    csv_watt.write_header({"phi","m","n","k","function",
                           "relerr_max","relerr_med",
                           "watt","GFLOPS_per_watt"});

    // 控制台表头（固定宽度列）
    std::cout
        << std::left
        << std::setw(6)  << "phi"
        << std::setw(6)  << "size"
        << std::setw(24) << "function"
        << std::setw(14) << "err_max"
        << std::setw(14) << "err_med"
        << std::setw(12) << "ms/iter"
        << std::setw(12) << "GFLOPS"
        << std::setw(10) << "W"
        << "GFLOPS/W"
        << '\n'
        << std::string(98, '-') << '\n';

    for (double phi : phi_list)
    {
        
        for(int mode=0; mode<2; ++mode)
        {
            bool fastmode = mode;
        for (size_t sz : size_list)
        {
            const size_t m = sz, n = sz, k = sz;

            std::vector<double> A(m * k), B(k * n), C(m * n);
            std::vector<double> C1_ref(m * n, 0.0), C2_ref(m * n, 0.0);

            makemat::randmat(m, k, A.data(), phi, seed);
            makemat::randmat(k, n, B.data(), phi, seed + 1);

            // 参考值：eval::simple_gemm(m, p, n_inner, A, B, C1, C2)
            // A 是 m×k，B 是 k×n → p=n，n_inner=k
            eval::simple_gemm(m, n, k,
                              A.data(), B.data(),
                              C1_ref.data(), C2_ref.data());

            // 预热（同时建立 B prepack 缓存）
            std::vector<int8_t> cached_B;
            bool cache_valid = false;

            oz2::cpu::gemm_os2_fp64_final(
                m, n, k,
                A.data(), k, B.data(), n, C.data(), n,
                num_moduli, 1.0, 0.0,
                fastmode, parallel, backend,
                &cached_B, &cache_valid);

            // 误差（用预热结果）
            auto [max_err, med_err] = compute_errors(
                m, n, C.data(), C1_ref.data(), C2_ref.data());

            // 计时热循环（B 已缓存）
            Timer t; t.start();
            for (int rep = 0; rep < iterations; ++rep)
            {
                oz2::cpu::gemm_os2_fp64_final(
                    m, n, k,
                    A.data(), k, B.data(), n, C.data(), n,
                    num_moduli, 1.0, 0.0,
                    fastmode, parallel, backend,
                    &cached_B, &cache_valid);
            }
            double total_ms = t.stop() * 1000.0 / iterations;
            double gflops   = 2.0 * m * n * k / (total_ms * 1e-3) / 1e9;

            // 功耗（proc_pid_rusage，无需 sudo）
            auto watt_res = getWatt::getWatt([&]() {
                oz2::cpu::gemm_os2_fp64_final(
                    m, n, k,
                    A.data(), k, B.data(), n, C.data(), n,
                    num_moduli, 1.0, 0.0,
                    fastmode, parallel, backend,
                    &cached_B, &cache_valid);
            }, m, n, k);

            double avg_w     = watt_res[0];
            double gflops_pw = (avg_w > 0.0) ? (gflops / avg_w) : -1.0;

            std::string func_name = "SME_OPTIMAL_" + std::to_string(num_moduli);

            // ── 写 CSV（科学计数法，不会截断为 0）────────────────────
            csv_time.write_row({
                fmt_f(phi), std::to_string(m), std::to_string(n),
                std::to_string(k), func_name,
                fmt_e(max_err), fmt_e(med_err),          // <-- 科学计数
                fmt_f(gflops, 4), fmt_f(total_ms, 4)
            });

            csv_watt.write_row({
                fmt_f(phi), std::to_string(m), std::to_string(n),
                std::to_string(k), func_name,
                fmt_e(max_err), fmt_e(med_err),          // <-- 科学计数
                (avg_w    > 0.0 ? fmt_f(avg_w,    4) : "N/A"),
                (gflops_pw > 0.0 ? fmt_f(gflops_pw,4) : "N/A")
            });

            // ── 控制台（单一输出点，顺序对齐）────────────────────────
            std::cout
                << std::left
                << std::setw(6)  << fmt_f(phi, 1)
                << std::setw(6)  << sz
                << std::setw(24) << func_name
                << std::setw(14) << fmt_e(max_err, 3)
                << std::setw(14) << fmt_e(med_err, 3)
                << std::setw(12) << fmt_f(total_ms, 3)
                << std::setw(12) << fmt_f(gflops,  2)
                << std::setw(10) << (avg_w > 0.0 ? fmt_f(avg_w, 2) : "N/A")
                << (gflops_pw > 0.0 ? fmt_f(gflops_pw, 2) : "N/A")
                << '\n';
        }
    }
    }

    std::cout << "\n[bench] Done -> results/oz2_results_d_*_sme_optimal.csv\n";
    return 0;
}