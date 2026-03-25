// bench_ozaki_profiling.cpp
// 论文级 profiling：拆分 Ozaki Scheme II 各阶段耗时（模数遍历版本）
// 模拟 cpu_gemm_os2_final 的并行结构，分别计时 scaling、gemm、conv、inverse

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
#include <omp.h>   // OpenMP 并行

#include "../utils/make_matrix.hpp"
#include "../utils/timer.hpp"
#include "../utils/csv_writer.hpp"
#include "../utils/eval.hpp"

#include "../../include/common/ozaki_traits.hpp"
#include "../../include/cpu/cpu_scaling_fast_parallel.hpp"
#include "../../include/cpu/cpu_scaling_accu_parallel.hpp"
#include "../../include/cpu/cpu_conv32i_2_8i.hpp"
#include "../../include/cpu/cpu_inverse_scaling.hpp"
#include "../../include/sme/sme_gemm_os2.hpp"
#include "../../include/cpu/cpu_gemm_os2_final.hpp"

using namespace oz2;

// ====== 科学计数格式 ======
static std::string fmt_e(double v)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6e", v);
    return buf;
}

// ====== 误差 ======
static std::pair<double,double> compute_err(
    size_t m, size_t n,
    const double* C,
    const double* C1,
    const double* C2)
{
    size_t total = m*n;
    double maxe = 0.0;
    std::vector<double> rel(total);

    for(size_t i=0;i<total;i++){
        double ref = C1[i]+C2[i];
        double err = std::abs(C[i]-ref);
        double r = (std::abs(ref)>1e-300)? err/std::abs(ref):err;
        rel[i]=r;
        maxe = std::max(maxe,r);
    }

    std::nth_element(rel.begin(), rel.begin()+total/2, rel.end());
    return {maxe, rel[total/2]};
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
    filepath /= "oz2_profiling_" + timestamp + ".csv";
    std::string filename = filepath.string();

    // ==================== 创建 CSV 写入器（带异常捕获） ====================
    CSVWriter csv(filename);
    try {
        csv.write_header({
            "phi","moduli","m","n","k","fastmode",
            "relerr_max","relerr_med",
            "GFLOPS","total_ms",
            "scaling_ms","gemm_ms","conv_ms","inv_ms"
        });
    } catch (const std::exception& e) {
        std::cerr << "错误：无法写入 CSV 文件头：" << e.what() << std::endl;
        return 1;
    }

    const std::vector<size_t> sizes = {512, 1024, 2048, 4096, 8192, 16384};
    const std::vector<double> phi_list = {0.5};
    const std::vector<unsigned> moduli_list = {2,4,6,8,10,12,14,16,18,20}; // 
    const int iterations = 10;

    // 固定使用的模式（可调整）
    bool fastmode = true;          
    const bool parallel_part1 = true;    // scaling 使用并行版本
    const oz2::cpu::GemmBackend backend = oz2::cpu::GemmBackend::SME_PREPACK_B; // 使用预打包 B

    std::cout << "\n=== Ozaki Profiling (SME optimal, fastmode=" << fastmode << ", parallel_part1=" << parallel_part1 << ") ===\n";

    for(double phi : phi_list)
    
    // for(int mode=1; mode>=0; --mode)
    // {
    //     fastmode = mode;
    for(size_t sz : sizes)
    {
        size_t m=sz, n=sz, k=sz;
        const size_t sizeA = m*k, sizeB = n*k, sizeC = m*n;
        const size_t lda8i = k, ldb8i = k, ldc32i = n; // 定义 stride

        std::vector<double> A(m*k), B(k*n), C(m*n);
        std::vector<double> C1(m*n,0.0), C2(m*n,0.0);

        makemat::randmat(m,k,A.data(),phi,123);
        makemat::randmat(k,n,B.data(),phi,456);

        eval::simple_gemm(m,n,k,A.data(),B.data(),C1.data(),C2.data());

     // ===== 模数循环 =====
        for(unsigned S : moduli_list)
        {
            bool P_is_double = (S <= 7);
            const unsigned table_idx = S - 2;

            // 根据 fastmode 决定 buffer 大小
            // accu 模式需要多 1 个空间存放 high-bits
            const unsigned num_A8i = S + (fastmode ? 0 : 1);
            const unsigned num_B8i = S + (fastmode ? 0 : 1);

            std::vector<int8_t>  A8i(num_A8i * sizeA);
            std::vector<int8_t>  B8i(num_B8i * sizeB);
            std::vector<int8_t>  C8i(S * sizeC);
            std::vector<int32_t> C32i_accu(sizeC); // accu 模式 Part1 专用的中间 buffer
            std::vector<int16_t> sftA(m), sftB(n);

            // accu 模式的偏移地址
            const size_t offsetA = sizeA * S;
            const size_t offsetB = sizeB * S;
            int8_t* A8i_high = fastmode ? nullptr : A8i.data() + offsetA;
            int8_t* B8i_high = fastmode ? nullptr : B8i.data() + offsetB;

            std::vector<int8_t> B_packed; 
            if (backend == oz2::cpu::GemmBackend::SME_PREPACK_B) {
                B_packed.resize(S * sizeB);
            }

            // ===== warmup =====
            if (fastmode) {
                if (parallel_part1) {
                    cpu::fast::scaling_fast_fp64_parallel(
                        CublasOperation::N, CublasOperation::N,
                        m, n, k, S,
                        A.data(), k, A8i.data(), lda8i, sizeA, sftA.data(),
                        B.data(), n, B8i.data(), ldb8i, sizeB, sftB.data(),
                        table_idx, false, false);
                } else {
                    cpu::fast::scaling_fast_fp64(
                        CublasOperation::N, CublasOperation::N,
                        m, n, k, S,
                        A.data(), k, A8i.data(), lda8i, sizeA, sftA.data(),
                        B.data(), n, B8i.data(), ldb8i, sizeB, sftB.data(),
                        table_idx, false, false);
                }
            } else {
                // 正确传递 accu 参数：增加 A8i_high, B8i_high, C32i_accu
                if (parallel_part1) {
                    oz2::cpu::accu::scaling_accu_fp64_parallel(
                        CublasOperation::N, CublasOperation::N,
                        m, n, k, S,
                        A.data(), k, A8i.data(), A8i_high, lda8i, sizeA, sftA.data(),
                        B.data(), n, B8i.data(), B8i_high, ldb8i, sizeB, sftB.data(),
                        C32i_accu.data(), ldc32i, table_idx, false, false
                    );
                } else {
                    oz2::cpu::accu::scaling_accu_fp64(
                        CublasOperation::N, CublasOperation::N,
                        m, n, k, S,
                        A.data(), k, A8i.data(), A8i_high, lda8i, sizeA, sftA.data(),
                        B.data(), n, B8i.data(), B8i_high, ldb8i, sizeB, sftB.data(),
                        C32i_accu.data(), ldc32i, table_idx, false, false
                    );
                }
            }

            if (backend == oz2::cpu::GemmBackend::SME_PREPACK_B) {
                cpu::sme::prepare_B_packed(S, n, k, B8i.data(), B_packed.data());
            }

            // ===== timers =====
            double t_scal=0, t_gemm=0, t_conv=0, t_inv=0;

            for(int it=0; it<iterations; ++it)
            {
                // ---- Part1 scaling ----
                Timer t;
                t.start();
                if (fastmode) {
                    if (parallel_part1) {
                        cpu::fast::scaling_fast_fp64_parallel(
                            CublasOperation::N, CublasOperation::N,
                            m,n,k,S,
                            A.data(),k,A8i.data(),k,sizeA,sftA.data(),
                            B.data(),n,B8i.data(),k,sizeB,sftB.data(),
                            S-2,false,false);
                    } else {
                        cpu::fast::scaling_fast_fp64(
                            CublasOperation::N, CublasOperation::N,
                            m,n,k,S,
                            A.data(),k,A8i.data(),k,sizeA,sftA.data(),
                            B.data(),n,B8i.data(),k,sizeB,sftB.data(),
                            S-2,false,false);
                    }
                } else {
                    // 修正后的 accu scaling 计时
                    if (parallel_part1) {
                        oz2::cpu::accu::scaling_accu_fp64_parallel(
                            CublasOperation::N, CublasOperation::N,
                            m, n, k, S,
                            A.data(), k, A8i.data(), A8i_high, lda8i, sizeA, sftA.data(),
                            B.data(), n, B8i.data(), B8i_high, ldb8i, sizeB, sftB.data(),
                            C32i_accu.data(), ldc32i, table_idx, false, false);
                    } else {
                        oz2::cpu::accu::scaling_accu_fp64(
                            CublasOperation::N, CublasOperation::N,
                            m, n, k, S,
                            A.data(), k, A8i.data(), A8i_high, lda8i, sizeA, sftA.data(),
                            B.data(), n, B8i.data(), B8i_high, ldb8i, sizeB, sftB.data(),
                            C32i_accu.data(), ldc32i, table_idx, false, false);
                    }
                }
                t_scal += t.stop();

                // ---- Part2 GEMM + conv (并行 over residues) ----
                // 使用 OpenMP 并行，每个线程处理部分 residues，内部顺序执行 GEMM 和 conv
                // 分别计时 GEMM 和 conv，使用线程局部累加
                double gemm_local = 0.0, conv_local = 0.0;

#pragma omp parallel reduction(+:gemm_local,conv_local)
                {
                    // 线程局部缓冲区
                    std::vector<int32_t> C32i_local(sizeC);
                    std::vector<int8_t> packA_local(sizeA);
                    std::vector<int8_t> packB_local(sizeB);

#pragma omp for schedule(static)
                    for (unsigned i = 0; i < S; ++i) {
                        const int8_t* Ai = A8i.data() + i * sizeA;
                        const int8_t* Bi = (backend == oz2::cpu::GemmBackend::SME_PREPACK_B) ?
                                            B_packed.data() + i * sizeB :
                                            B8i.data() + i * sizeB;

                        // ---- GEMM 部分 ----
                        Timer t_gemm_local;
                        t_gemm_local.start();
                        if (backend == oz2::cpu::GemmBackend::SME_PREPACK_B) {
                            cpu::sme::gemm_int8_os2_prepack(
                                m, n, k, Ai, Bi,
                                C32i_local.data(), packA_local.data());
                        } else {
                            // 其他后端（如 SME 无预打包）暂不实现
                            std::cerr << "Error: Only SME_PREPACK_B supported in profiling" << std::endl;
                            exit(1);
                        }
                        gemm_local += t_gemm_local.stop();

                        // ---- conv 部分 ----
                        Timer t_conv_local;
                        t_conv_local.start();
                        cpu::conv32i_2_8i_cpu(i, sizeC, C32i_local.data(),
                                              C8i.data() + i * sizeC);
                        conv_local += t_conv_local.stop();
                    }
                }

                t_gemm += gemm_local;
                t_conv += conv_local;

                // ---- Part3+4 inverse scaling ----
                t.start();
                cpu::inverse_scaling_fp64(
                    P_is_double, S, m, n,
                    C8i.data(), n, sizeC,
                    C.data(), n,
                    sftA.data(), sftB.data(),
                    1.0, 0.0);
                t_inv += t.stop();
            }

            double total = t_scal + t_gemm + t_conv + t_inv;

            double ms_total = total*1000/iterations;
            double ms_scal  = t_scal*1000/iterations;
            double ms_gemm  = t_gemm*1000/iterations;
            double ms_conv  = t_conv*1000/iterations;
            double ms_inv   = t_inv*1000/iterations;

            double gflops = 2.0*m*n*k / (ms_total*1e-3) / 1e9; // 注意：这里 ops 计算只考虑了矩阵乘法，未乘以 S,等效精度

            auto [e_max, e_med] = compute_err(m,n,C.data(),C1.data(),C2.data());

            try {
                csv.write_row({
                    std::to_string(phi),
                    std::to_string(S),
                    std::to_string(m),
                    std::to_string(n),
                    std::to_string(k),
                    fastmode ? "fast" : "accu",
                    fmt_e(e_max),
                    fmt_e(e_med),
                    std::to_string(gflops),
                    std::to_string(ms_total),
                    std::to_string(ms_scal),
                    std::to_string(ms_gemm),
                    std::to_string(ms_conv),
                    std::to_string(ms_inv)
                });
            } catch (const std::exception& e) {
                std::cerr << "警告：写入 CSV 行失败：" << e.what() << std::endl;
            }

            std::cout << "phi="<<phi<<" size="<<sz<<" S="<<S
                      << " total="<<ms_total<<" ms"
                      << " scal="<<ms_scal<<" gemm="<<ms_gemm
                      << " conv="<<ms_conv<<" inv="<<ms_inv
                      << " gemm%="<<(ms_gemm/ms_total*100)<<"%\n";
        }
   // }
}

    std::cout << "\n[profiling] done → " << filename << "\n";
}