// // bench_paper_main.cpp
// #include <iostream>
// #include <vector>
// #include <string>
// #include <iomanip>
// #include <algorithm>

// #include "../utils/make_matrix.hpp"
// #include "../utils/timer.hpp"
// #include "../utils/csv_writer.hpp"
// #include "../utils/eval.hpp"
// #include "../utils/format.hpp"

// #include "../../include/cpu/cpu_gemm_os2_final.hpp"

// using namespace oz2;

// static std::string fmt_f(double v, int prec = 6)
// {
//     char buf[64];
//     std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
//     return buf;
// }
// static std::string fmt_e(double v, int prec = 6)
// {
//     char buf[64];
//     std::snprintf(buf, sizeof(buf), "%.*e", prec, v);
//     return buf;
// }

// // ---------- 误差 ----------
// static std::pair<double,double> compute_error(
//     size_t m, size_t n,
//     const double* C,
//     const double* C1_ref,
//     const double* C2_ref)
// {
//     size_t N = m*n;
//     double max_err = 0.0;

//     std::vector<double> rel(N);

//     for(size_t i=0;i<N;i++){
//         double ref = C1_ref[i] + C2_ref[i];
//         double err = std::abs(C[i] - ref);
//         double r = (std::abs(ref)>1e-300) ? err/std::abs(ref) : err;

//         rel[i] = r;
//         max_err = std::max(max_err, r);
//     }

//     std::nth_element(rel.begin(), rel.begin()+N/2, rel.end());
//     double med = rel[N/2];

//     return {max_err, med};
// }

// int main()
// {
//     // ===== 论文核心参数 =====
//     const std::vector<size_t> sizes = {512, 1024, 2048, 4096};
//     const std::vector<unsigned> moduli_list = {2,4,6,8,10,12,14,16,18,20};

//     const int iterations = 20;
//     const uint64_t seed = 0x20260320ULL;

//     CSVWriter csv("results/paper_main.csv");
//     csv.write_header({
//         "size","moduli","mode",
//         "time_ms","GFLOPS",
//         "max_rel_err","med_rel_err"
//     });

//     std::cout << "\n=== PAPER MAIN EXPERIMENT ===\n";

//     for(size_t sz : sizes)
//     {
//         size_t m=sz,n=sz,k=sz;

//         std::vector<double> A(m*k), B(k*n), C(m*n);
//         std::vector<double> C1_ref(m*n), C2_ref(m*n);

//         makemat::randmat(m,k,A.data(),1.0,seed);
//         makemat::randmat(k,n,B.data(),1.0,seed+1);

//         // 高精度参考
//         eval::simple_gemm(m,n,k,A.data(),B.data(),
//                           C1_ref.data(),C2_ref.data());

//         for(unsigned S : moduli_list)
//         {
//             for(int mode=0; mode<2; ++mode)
//             {
//                 bool fastmode = mode;
//                 bool parallel = true;

//                 std::vector<int8_t> cached_B;
//                 bool cache_valid=false;

//                 // ---------- 计时 ----------
//                 Timer t; t.start();

//                 for(int it=0; it<iterations; ++it)
//                 {
//                     cpu::gemm_os2_fp64_final(
//                         m,n,k,
//                         A.data(),k,
//                         B.data(),n,
//                         C.data(),n,
//                         S,
//                         1.0,0.0,
//                         fastmode,
//                         parallel,
//                         cpu::GemmBackend::SME_PREPACK_B,
//                         &cached_B,&cache_valid
//                     );
//                 }

//                 double ms = t.stop()*1000.0/iterations;

//                 double ops = 2.0*m*n*k*S;
//                 double gflops = ops/(ms*1e-3)/1e9;

//                 // ---------- 误差 ----------
//                 auto [max_err, med_err] =
//                     compute_error(m,n,C.data(),
//                                   C1_ref.data(),C2_ref.data());

//                 csv.write_row({
//                     std::to_string(sz),
//                     std::to_string(S),
//                     fastmode?"fast":"accu",
//                     std::to_string(ms),
//                     std::to_string(gflops),
//                     fmt::fmt_e(max_err),
//                     fmt::fmt_e(med_err)
//                 });

//                 std::cout << sz << " S="<<S
//                           << (fastmode?" fast":" accu")
//                           << "  " << ms << " ms  "
//                           << gflops << " GF  err="
//                           << max_err << "\n";
//             }
//         }
//     }

//     std::cout << "\nSaved → results/paper_main.csv\n";
//     return 0;
// }


// bench_paper_main.cpp
#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <filesystem>
#include <system_error>

#include "../utils/make_matrix.hpp"
#include "../utils/timer.hpp"
#include "../utils/csv_writer.hpp"
#include "../utils/eval.hpp"
#include "../utils/format.hpp"

#include "../../include/cpu/cpu_gemm_os2_final.hpp"


using namespace oz2;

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

// ---------- 误差 ----------
static std::pair<double,double> compute_error(
    size_t m, size_t n,
    const double* C,
    const double* C1_ref,
    const double* C2_ref)
{
    size_t N = m*n;
    double max_err = 0.0;

    std::vector<double> rel(N);

    for(size_t i=0;i<N;i++){
        double ref = C1_ref[i] + C2_ref[i];
        double err = std::abs(C[i] - ref);
        double r = (std::abs(ref)>1e-300) ? err/std::abs(ref) : err;

        rel[i] = r;
        max_err = std::max(max_err, r);
    }

    std::nth_element(rel.begin(), rel.begin()+N/2, rel.end());
    double med = rel[N/2];

    return {max_err, med};
}

int main()
{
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
    filepath /= "paper_main_" + timestamp + ".csv";
    std::string filename = filepath.string();

    // ==================== 创建 CSV 写入器（带异常捕获） ====================
    CSVWriter csv(filename);
    try {
        csv.write_header({
            "size","moduli","mode",
            "time_ms","GFLOPS",
            "max_rel_err","med_rel_err"
        });
    } catch (const std::exception& e) {
        std::cerr << "错误：无法写入 CSV 文件头：" << e.what() << std::endl;
        return 1;
    }

    // ===== 论文核心参数 =====
    const std::vector<size_t> sizes = {512, 1024, 2048, 4096};
    const std::vector<unsigned> moduli_list = {2,4,6,8,10,12,14,16,18,20};

    const int iterations = 20;
    const uint64_t seed = 0x20260320ULL;

    std::cout << "\n=== PAPER MAIN EXPERIMENT ===\n";

    for(size_t sz : sizes)
    {
        size_t m=sz,n=sz,k=sz;

        std::vector<double> A(m*k), B(k*n), C(m*n);
        std::vector<double> C1_ref(m*n), C2_ref(m*n);

        makemat::randmat(m,k,A.data(),1.0,seed);
        makemat::randmat(k,n,B.data(),1.0,seed+1);

        // 高精度参考
        eval::simple_gemm(m,n,k,A.data(),B.data(),
                          C1_ref.data(),C2_ref.data());

        for(unsigned S : moduli_list)
        {
            for(int mode=0; mode<2; ++mode)
            {
                bool fastmode = mode;
                bool parallel = true;

                std::vector<int8_t> cached_B;
                bool cache_valid=false;

                // ---------- 计时 ----------
                Timer t; t.start();

                for(int it=0; it<iterations; ++it)
                {
                    cpu::gemm_os2_fp64_final(
                        m,n,k,
                        A.data(),k,
                        B.data(),n,
                        C.data(),n,
                        S,
                        1.0,0.0,
                        fastmode,
                        parallel,
                        cpu::GemmBackend::SME_PREPACK_B,
                        &cached_B,&cache_valid
                    );
                }

                double ms = t.stop()*1000.0/iterations;

                double ops = 2.0*m*n*k*S;
                double gflops = ops/(ms*1e-3)/1e9;

                // ---------- 误差 ----------
                auto [max_err, med_err] =
                    compute_error(m,n,C.data(),
                                  C1_ref.data(),C2_ref.data());

                try {
                    csv.write_row({
                        std::to_string(sz),
                        std::to_string(S),
                        fastmode?"fast":"accu",
                        std::to_string(ms),
                        std::to_string(gflops),
                        fmt_e(max_err),
                        fmt_e(med_err)
                    });
                } catch (const std::exception& e) {
                    std::cerr << "警告：写入 CSV 行失败：" << e.what() << std::endl;
                }

                std::cout << sz << " S="<<S
                          << (fastmode?" fast":" accu")
                          << "  " << ms << " ms  "
                          << gflops << " GF  err="
                          << max_err << "\n";
            }
        }
    }

    std::cout << "\n结果已保存至: " << filename << "\n";
    return 0;
}