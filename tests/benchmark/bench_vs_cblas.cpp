// // bench_vs_cblas.cpp
// #include <iostream>
// #include <vector>
// #include <string>
// #include <iomanip>
// #include <cmath>

// #include "../utils/make_matrix.hpp"
// #include "../utils/timer.hpp"
// #include "../utils/csv_writer.hpp"
// #include "../utils/getWatt.hpp"
// #include "../utils/format.hpp"

// #include "../../include/cpu/cpu_gemm_os2_final.hpp"


// #ifdef __APPLE__
// #include <Accelerate/Accelerate.h>
// #endif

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


// static double max_rel_error(
//     const std::vector<double>& C,
//     const std::vector<double>& Ref)
// {
//     double maxe=0.0;
//     for(size_t i=0;i<C.size();i++){
//         double err = std::abs(C[i]-Ref[i]);
//         double r = (std::abs(Ref[i])>1e-300) ? err/std::abs(Ref[i]) : err;
//         maxe = std::max(maxe,r);
//     }
//     return maxe;
// }

// int main()
// {
//     const std::vector<size_t> sizes = {256,512,1024,2048,4096};//
//     const unsigned S = 14;
//     const int iterations = 20;

//     CSVWriter csv("results/vs_cblas.csv");
//     csv.write_header({
//         "size","method","time_ms","GFLOPS","watt","rel_err"
//     });

//     for(size_t sz: sizes)
//     {
//         size_t m=sz,n=sz,k=sz;

//         std::vector<double> A(m*k),B(k*n);
//         std::vector<double> C(m*n),C_ref(m*n);

//         makemat::randmat(m,k,A.data(),1.0,123);
//         makemat::randmat(k,n,B.data(),1.0,456);

//         // ---------- CBLAS ----------
//         Timer t1; t1.start();
//         // ---------- CBLAS 计时与功耗 ----------
//         auto w_cblas = getWatt::getWatt([&](){
//             for(int i=0; i<iterations; i++){
//                 #ifdef __APPLE__
//                 cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,
//                             m,n,k,1.0,A.data(),k,B.data(),n,0.0,C_ref.data(),n);
//                 #endif
//             }
//         }, m, n, k);

//         double ms_cblas = (w_cblas[1] * 1000.0) / iterations; // w_cblas[1] 是总墙钟时间
//         double watt_cblas = w_cblas[0];
//         double gflops_cblas = 2.0*m*n*k/(ms_cblas*1e-3)/1e9;

// //         for(int i=0;i<iterations;i++){
// // #ifdef __APPLE__
// //             cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,
// //                 m,n,k,1.0,A.data(),k,B.data(),n,0.0,C_ref.data(),n);
// // #endif
// //         }
// //         double ms_cblas = t1.stop()*1000.0/iterations;
// //         double gflops_cblas = 2.0*m*n*k/(ms_cblas*1e-3)/1e9;

//         // ---------- Ozaki ----------
//         std::vector<int8_t> cached_B;
//         bool cache_valid=false;

//         Timer t2; t2.start();
//         for(int i=0;i<iterations;i++){
//             cpu::gemm_os2_fp64_final(
//                 m,n,k,
//                 A.data(),k,B.data(),n,C.data(),n,
//                 S,1.0,0.0,
//                 true,true,
//                 cpu::GemmBackend::SME_PREPACK_B,
//                 &cached_B,&cache_valid
//             );
//         }
//         double ms_oz = t2.stop()*1000.0/iterations;
//         double gflops_oz = 2.0*m*n*k*S/(ms_oz*1e-3)/1e9;

//         double err = max_rel_error(C,C_ref);

//         // ---------- 功耗 ----------
//         auto w = getWatt::getWatt([&](){
//             cpu::gemm_os2_fp64_final(
//                 m,n,k,
//                 A.data(),k,B.data(),n,C.data(),n,
//                 S,1.0,0.0,
//                 true,true,
//                 cpu::GemmBackend::SME_PREPACK_B,
//                 &cached_B,&cache_valid);
//         },m,n,k);

//         double watt = w[0];

//         // csv.write_row({
//         //     std::to_string(sz),"CBLAS",
//         //     std::to_string(ms_cblas),
//         //     std::to_string(gflops_cblas),
//         //     "N/A","0"
//         // });
//         // 写入 CSV 时替换 "N/A"
//         csv.write_row({
//             std::to_string(sz), "CBLAS",
//             std::to_string(ms_cblas),
//             std::to_string(gflops_cblas),
//             std::to_string(watt_cblas), // 现在的功耗值
//             "0"
//         });

//         csv.write_row({
//             std::to_string(sz),"OZAKI",
//             std::to_string(ms_oz),
//             std::to_string(gflops_oz),
//             std::to_string(watt),
//             fmt_e(err)
//         });

//         std::cout << sz
//                   << "  ozaki="<<ms_oz
//                   << "  cblas="<<ms_cblas
//                   << "  err="<<err
//                   << "\n";
//     }

//     return 0;
// }




// bench_vs_cblas.cpp
#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <cmath>
#include <filesystem>
#include <chrono>
#include <sstream>
#include <ctime>

#include "../utils/make_matrix.hpp"
#include "../utils/timer.hpp"
#include "../utils/csv_writer.hpp"
#include "../utils/getWatt.hpp"
#include "../utils/format.hpp"
#include "../utils/eval.hpp"

#include "../../include/cpu/cpu_gemm_os2_final.hpp"

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

using namespace oz2;

static std::string fmt_e(double v, int prec = 6)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*e", prec, v);
    return buf;
}

int main()
{
    const std::vector<size_t> sizes = {256, 512, 1024, 2048}; // 可加 4096
    const std::vector<unsigned> moduli_list = {14, 16, 18};
    const int iterations = 20;

    // 创建输出目录和带时间戳的文件名
    std::error_code ec;
    std::filesystem::create_directories("results", ec);
    if (ec) {
        std::cerr << "错误：无法创建目录 'results'：" << ec.message() << std::endl;
        return 1;
    }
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
    std::filesystem::path filepath = "results";
    filepath /= "vs_cblas_" + timestamp + ".csv";
    std::string filename = filepath.string();

    CSVWriter csv(filename);
    csv.write_header({
        "size", "method", "time_ms", "GFLOPS", "watt", "rel_err"
    });

    for (size_t sz : sizes)
    {
        size_t m = sz, n = sz, k = sz;

        std::vector<double> A(m * k), B(k * n);
        // 改用更明确的变量名，避免潜在冲突
        std::vector<double> cblas_result(m * n);
        std::vector<double> ozaki_result(m * n);
        std::vector<double> ref_high(m * n);

        makemat::randmat(m, k, A.data(), 1.0, 123);
        makemat::randmat(k, n, B.data(), 1.0, 456);

        // ---------- 高精度参考 ----------
        std::vector<double> C1_ref(m * n), C2_ref(m * n);
        eval::simple_gemm(m, n, k, A.data(), B.data(), C1_ref.data(), C2_ref.data());
        for (size_t i = 0; i < m * n; ++i) {
            ref_high[i] = C1_ref[i] + C2_ref[i];
        }

        // ---------- CBLAS 测量（只测一次）----------
        auto w_cblas = getWatt::getWatt([&]() {
            for (int i = 0; i < iterations; ++i) {
#ifdef __APPLE__
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            m, n, k, 1.0, A.data(), k, B.data(), n, 0.0, cblas_result.data(), n);
#endif
            }
        }, m, n, k);

        double ms_cblas = (w_cblas[1] * 1000.0) / iterations;
        double watt_cblas = w_cblas[0];
        double gflops_cblas = 2.0 * m * n * k / (ms_cblas * 1e-3) / 1e9;
        double err_cblas = eval::compute_error(m, n, ref_high.data(), cblas_result.data()).max_rel_error;

        csv.write_row({
            std::to_string(sz), "CBLAS",
            std::to_string(ms_cblas),
            std::to_string(gflops_cblas),
            std::to_string(watt_cblas),
            fmt_e(err_cblas)
        });

        // ---------- 针对每个模数测量 Ozaki ----------
        for (unsigned S : moduli_list)
        {
            std::vector<int8_t> cached_B;
            bool cache_valid = false;

            // 计时
            Timer t2;
            t2.start();
            for (int i = 0; i < iterations; ++i) {
                cpu::gemm_os2_fp64_final(
                    m, n, k,
                    A.data(), k, B.data(), n, ozaki_result.data(), n,
                    S, 1.0, 0.0,
                    true, true,
                    cpu::GemmBackend::SME_PREPACK_B,
                    &cached_B, &cache_valid);
            }
            double ms_oz = t2.stop() * 1000.0 / iterations;
            double gflops_oz = 2.0 * m * n * k * S / (ms_oz * 1e-3) / 1e9;

            // 误差
            double err_oz = eval::compute_error(m, n, ref_high.data(), ozaki_result.data()).max_rel_error;

            // 功耗
            auto w_oz = getWatt::getWatt([&]() {
                cpu::gemm_os2_fp64_final(
                    m, n, k,
                    A.data(), k, B.data(), n, ozaki_result.data(), n,
                    S, 1.0, 0.0,
                    true, true,
                    cpu::GemmBackend::SME_PREPACK_B,
                    &cached_B, &cache_valid);
            }, m, n, k);
            double watt_oz = w_oz[0];

            std::string method_name = "Ozaki_" + std::to_string(S);
            csv.write_row({
                std::to_string(sz), method_name,
                std::to_string(ms_oz),
                std::to_string(gflops_oz),
                std::to_string(watt_oz),
                fmt_e(err_oz)
            });

            std::cout << sz << " S=" << S
                      << "  ozaki=" << ms_oz
                      << "  err=" << err_oz << "\n";
        }

        std::cout << sz << " CBLAS: " << ms_cblas << " ms, err=" << err_cblas << "\n";
    }

    std::cout << "\n结果已保存至: " << filename << "\n";
    return 0;
}





// #include <iostream>
// #include <vector>
// #include <string>
// #include <iomanip>
// #include <cmath>

// #include "../utils/make_matrix.hpp"
// #include "../utils/timer.hpp"
// #include "../utils/csv_writer.hpp"
// #include "../utils/getWatt.hpp"
// #include "../utils/format.hpp"
// #include "../utils/eval.hpp"                    // 添加 eval 头文件

// #include "../../include/cpu/cpu_gemm_os2_final.hpp"

// #ifdef __APPLE__
// #include <Accelerate/Accelerate.h>
// #endif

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

// int main()
// {
//     const std::vector<size_t> sizes = {256, 512, 1024, 2048};//,4096
//     const std::vector<unsigned> moduli_list = {14, 15, 16};
//     const int iterations = 20;

//     // 创建输出目录和带时间戳的文件名（生产环境安全）
//     std::error_code ec;
//     std::filesystem::create_directories("results", ec);
//     if (ec) {
//         std::cerr << "错误：无法创建目录 'results'：" << ec.message() << std::endl;
//         return 1;
//     }
//     auto now = std::chrono::system_clock::now();
//     std::time_t t = std::chrono::system_clock::to_time_t(now);
//     std::tm tm_buf;
// #if defined(_WIN32)
//     if (gmtime_s(&tm_buf, &t) != 0) {
//         std::cerr << "错误：gmtime_s 失败" << std::endl;
//         return 1;
//     }
// #else
//     if (gmtime_r(&t, &tm_buf) == nullptr) {
//         std::cerr << "错误：gmtime_r 失败" << std::endl;
//         return 1;
//     }
// #endif
//     std::ostringstream oss;
//     oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
//     std::string timestamp = oss.str();
//     std::filesystem::path filepath = "results";
//     filepath /= "vs_cblas_" + timestamp + ".csv";
//     std::string filename = filepath.string();

//     CSVWriter csv(filename);
//     csv.write_header({
//         "size", "method", "time_ms", "GFLOPS", "watt", "rel_err"
//     });

//     for (size_t sz : sizes)
//     {
//         size_t m = sz, n = sz, k = sz;

//         std::vector<double> A(m * k), B(k * n);
//         std::vector<double> C_cblas(m * n), C_ozaki(m * n);
//         std::vector<double> C_ref_high(m * n);    // 高精度参考结果

//         makemat::randmat(m, k, A.data(), 1.0, 123);
//         makemat::randmat(k, n, B.data(), 1.0, 456);

//         // ---------- 高精度参考（使用 double-double）----------
//         std::vector<double> C1_ref(m * n), C2_ref(m * n);
//         eval::simple_gemm(m, n, k, A.data(), B.data(), C1_ref.data(), C2_ref.data());
//         for (size_t i = 0; i < m * n; ++i) {
//             C_ref_high[i] = C1_ref[i] + C2_ref[i];
//         }

//     for(unsigned S : moduli_list)
//     {

//         // ---------- CBLAS 计时与功耗 ----------
//         // 存储最后一次 CBLAS 的结果
//         auto w_cblas = getWatt::getWatt([&]() {
//             for (int i = 0; i < iterations; ++i) {
// #ifdef __APPLE__
//                 cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
//                             m, n, k, 1.0, A.data(), k, B.data(), n, 0.0, C_cblas.data(), n);
// #endif
//             }
//         }, m, n, k);

//         double ms_cblas = (w_cblas[1] * 1000.0) / iterations;
//         double watt_cblas = w_cblas[0];
//         double gflops_cblas = 2.0 * m * n * k / (ms_cblas * 1e-3) / 1e9;

//         // 计算 CBLAS 的相对误差
//         double err_cblas = eval::compute_error(m, n, C_ref_high.data(), C_cblas.data()).max_rel_error;

//         // ---------- Ozaki 计时 ----------
//         std::vector<int8_t> cached_B;
//         bool cache_valid = false;

//         Timer t2;
//         t2.start();
//         for (int i = 0; i < iterations; ++i) {
//             cpu::gemm_os2_fp64_final(
//                 m, n, k,
//                 A.data(), k, B.data(), n, C_ozaki.data(), n,
//                 S, 1.0, 0.0,
//                 true, true,
//                 cpu::GemmBackend::SME_PREPACK_B,
//                 &cached_B, &cache_valid);
//         }
//         double ms_oz = t2.stop() * 1000.0 / iterations;
//         double gflops_oz = 2.0 * m * n * k * S / (ms_oz * 1e-3) / 1e9;

//         // 计算 Ozaki 的相对误差
//         double err_oz = eval::compute_error(m, n, C_ref_high.data(), C_ozaki.data()).max_rel_error;

//         // ---------- Ozaki 功耗（单次测量）----------
//         auto w_oz = getWatt::getWatt([&]() {
//             cpu::gemm_os2_fp64_final(
//                 m, n, k,
//                 A.data(), k, B.data(), n, C_ozaki.data(), n,
//                 S, 1.0, 0.0,
//                 true, true,
//                 cpu::GemmBackend::SME_PREPACK_B,
//                 &cached_B, &cache_valid);
//         }, m, n, k);
//         double watt_oz = w_oz[0];

//         // 写入 CSV
//         csv.write_row({
//             std::to_string(sz), "CBLAS",
//             std::to_string(ms_cblas),
//             std::to_string(gflops_cblas),
//             std::to_string(watt_cblas),
//             fmt_e(err_cblas)
//         });
//         csv.write_row({
//             std::to_string(sz), "OZAKI",
//             std::to_string(ms_oz),
//             std::to_string(gflops_oz),
//             std::to_string(watt_oz),
//             fmt_e(err_oz)
//         });

//         std::cout << sz
//                   << "  ozaki=" << ms_oz
//                   << "  cblas=" << ms_cblas
//                   << "  err_oz=" << err_oz
//                   << "  err_cblas=" << err_cblas
//                   << "\n";
//     }
// }
    

//     std::cout << "\n结果已保存至: " << filename << "\n";
//     return 0;
// }