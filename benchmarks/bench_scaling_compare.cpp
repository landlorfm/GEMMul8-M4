// // bench_scaling_compare.cpp
// //
// // Isolated benchmark: cpu::scaling_fast_fp64 vs neon::scaling_fast_neon
// // Purpose: verify that the fesetround elimination actually speeds up Part1.
// //
// // Also measures end-to-end neon_os2_int8 vs cblas_dgemm.
// //
// // Build:
// // clang++ -std=c++17 -O3 -march=armv8-a+simd \                                        
// // src/cpu/cpu_os2_fp64.cpp \                                 
// // src/cpu/cpu_scaling_fast.cpp \                               
// // src/cpu/cpu_scaling_accu.cpp \                             
// // src/cpu/cpu_conv32i_2_8i.cpp \                             
// // src/cpu/cpu_inverse_scaling.cpp \                            
// // src/neon/neon_os2_fp64.cpp \    
// // src/neon/neon_scaling_fast.cpp \                         
// // src/neon/neon_part2_gemm.cpp \                      
// // benchmarks/bench_scaling_compare.cpp \
// // -I include -framework Accelerate -o bench_scaling
// //
// // Run:
// //   ./bench_scaling          # default sizes
// //   ./bench_scaling --csv    # CSV output for plotting

// // src/neon/neon_scaling_accu.cpp \  

// #include <cstdio>
// #include <cmath>
// #include <vector>
// #include <random>
// #include <chrono>
// #include <algorithm>
// #include <numeric>
// #include <string>

// #ifdef __APPLE__
// #  include <Accelerate/Accelerate.h>
// #else
// #  include <cblas.h>
// #endif

// #include "../src/common/ozaki_traits.hpp"
// #include "../src/neon/neon_scaling_fast.hpp"

// namespace oz2 {
// namespace cpu {
// namespace fast {
//     // Part1 only — original with fesetround
//     void scaling_fast_fp64(
//         CublasOperation opA, CublasOperation opB,
//         size_t m, size_t n, size_t k, unsigned s,
//         const double* A, size_t lda,
//         int8_t* A8i, size_t lda8i, size_t incA8i, int16_t* sftA,
//         const double* B, size_t ldb,
//         int8_t* B8i, size_t ldb8i, size_t incB8i, int16_t* sftB,
//         unsigned table_idx, bool skipA, bool skipB);
// }
// void gemm_os2_fp64(size_t m, size_t n, size_t k,
//     const double* A, size_t lda, const double* B, size_t ldb,
//     double* C, size_t ldc,
//     unsigned num_moduli, double alpha, double beta, bool fastmode);
// }
// namespace neon {
//     // Part1 only — NEON without fesetround
//     void scaling_fast_neon(
//         CublasOperation opA, CublasOperation opB,
//         size_t m, size_t n, size_t k, unsigned s,
//         const double* A, size_t lda,
//         int8_t* A8i, size_t lda8i, size_t incA8i, int16_t* sftA,
//         const double* B, size_t ldb,
//         int8_t* B8i, size_t ldb8i, size_t incB8i, int16_t* sftB,
//         unsigned table_idx, bool skipA, bool skipB);

//     // void gemm_os2_neon(size_t m, size_t n, size_t k,
//     //     const double* A, size_t lda, const double* B, size_t ldb,
//     //     double* C, size_t ldc,
//     //     unsigned num_moduli, double alpha, double beta, bool fastmode);
// }
//     namespace sme{
//         void gemm_os2_fp64_sme(
//         size_t m, size_t n, size_t k,
//         const double* A, size_t lda,
//         const double* B, size_t ldb,
//         double* C, size_t ldc,
//         unsigned num_moduli,
//         double alpha,
//         double beta,
//         bool fastmode
//     );
// }
// }

// // ── Timing ───────────────────────────────────────────────────
// template<typename Fn>
// static double median_ms(Fn&& fn, int warmup=3, int reps=7) {
//     for (int i=0;i<warmup;++i) fn();
//     std::vector<double> t(reps);
//     for (int i=0;i<reps;++i) {
//         auto t0=std::chrono::high_resolution_clock::now();
//         fn();
//         auto t1=std::chrono::high_resolution_clock::now();
//         t[i]=std::chrono::duration<double,std::milli>(t1-t0).count();
//     }
//     std::sort(t.begin(),t.end());
//     return t[reps/2];
// }

// static double gflops(size_t m, size_t n, size_t k, double ms) {
//     return 2.0*m*n*k / (ms*1e-3) / 1e9;
// }

// static double rel_err(size_t n2,
//     const double* ref, const double* test) {
//     double num=0,den=0;
//     for(size_t i=0;i<n2;++i){double d=test[i]-ref[i];num+=d*d;den+=ref[i]*ref[i];}
//     return den>0?std::sqrt(num/den):std::sqrt(num);
// }

// int main(int argc, char** argv) {
//     bool csv = false;
//     for (int i=1;i<argc;++i) if (std::string(argv[i])=="--csv") csv=true;

//     const unsigned s = 14;
//     std::mt19937_64 rng(42);
//     std::uniform_real_distribution<double> U(-1.0, 1.0);

//     // ── Section 1: isolated scaling benchmark ────────────────
//     // Compare only Part1 (scaling) time, same inputs.
//     if (!csv) {
//         printf("\n");
//         printf("╔══════════════════════════════════════════════════════╗\n");
//         printf("║  Part 1: Scaling isolation benchmark                 ║\n");
//         printf("║  s=%u, measuring only scaling (no GEMM, no CRT)      ║\n", s);
//         printf("╚══════════════════════════════════════════════════════╝\n\n");
//         printf("%-6s  %-10s  %-10s  %-8s  %-8s  %s\n",
//                "N", "cpu_ms", "neon_ms", "speedup", "GB/s", "note");
//         printf("%s\n", std::string(62,'-').c_str());
//     } else {
//         printf("# scaling_isolation s=%u\n", s);
//         printf("N,cpu_ms,neon_ms,speedup\n");
//     }

//     for (size_t N : {256, 512, 1024, 2048}) {
//         const size_t m=N, n=N, k=N;
//         std::vector<double> A(m*k), B(k*n);
//         for (auto& v:A) v=U(rng);
//         for (auto& v:B) v=U(rng);

//         const size_t lda8i = k;
//         const size_t ldb8i = k;
//         const size_t sizeA8i = lda8i * m;
//         const size_t sizeB8i = ldb8i * n;
//         const size_t incA8i = sizeA8i;
//         const size_t incB8i = sizeB8i;
//         const unsigned table_idx = s - 2;

//         std::vector<int8_t>  A8i_cpu(s*sizeA8i), B8i_cpu(s*sizeB8i);
//         std::vector<int16_t> sftA_cpu(m), sftB_cpu(n);
//         std::vector<int8_t>  A8i_neon(s*sizeA8i), B8i_neon(s*sizeB8i);
//         std::vector<int16_t> sftA_neon(m), sftB_neon(n);

//         double t_cpu = median_ms([&]{
//             oz2::cpu::fast::scaling_fast_fp64(
//                 oz2::CublasOperation::N, oz2::CublasOperation::N,
//                 m, n, k, s,
//                 A.data(), k,
//                 A8i_cpu.data(), lda8i, incA8i, sftA_cpu.data(),
//                 B.data(), n,
//                 B8i_cpu.data(), ldb8i, incB8i, sftB_cpu.data(),
//                 table_idx, false, false);
//         });

//         double t_neon = median_ms([&]{
//             oz2::neon::fast::scaling_fast_neon(
//                 oz2::CublasOperation::N, oz2::CublasOperation::N,
//                 m, n, k, s,
//                 A.data(), k,
//                 A8i_neon.data(), lda8i, incA8i, sftA_neon.data(),
//                 B.data(), n,
//                 B8i_neon.data(), ldb8i, incB8i, sftB_neon.data(),
//                 table_idx, false, false);
//         });

//         // verify sft arrays match
//         bool sft_match = true;
//         for (size_t i=0;i<m;++i) if (sftA_cpu[i]!=sftA_neon[i]) {sft_match=false;break;}
//         for (size_t i=0;i<n;++i) if (sftB_cpu[i]!=sftB_neon[i]) {sft_match=false;break;}

//         double speedup = t_cpu / t_neon;
//         // memory bandwidth: read A+B (doubles), write A8i+B8i (int8, s copies)
//         double bytes = (m*k + k*n)*8.0 + (m*k + k*n)*s*1.0;
//         double bw_gb = bytes / (t_neon*1e-3) / 1e9;

//         if (!csv) {
//             printf("%-6zu  %-10.2f  %-10.2f  %-8.2fx  %-8.1f  %s\n",
//                    N, t_cpu, t_neon, speedup, bw_gb,
//                    sft_match ? "sft=OK" : "sft=MISMATCH!");
//         } else {
//             printf("%zu,%.3f,%.3f,%.3f\n", N, t_cpu, t_neon, speedup);
//         }
//     }

//     // ── Section 2: end-to-end benchmark ──────────────────────
//     if (!csv) {
//         printf("\n");
//         printf("╔══════════════════════════════════════════════════════╗\n");
//         printf("║  End-to-end: neon_os2 vs cpu_os2 vs cblas  (s=%u)    ║\n", s);
//         printf("╚══════════════════════════════════════════════════════╝\n\n");
//         printf("%-6s  %-10s  %-10s  %-10s  %-8s  %-8s\n",
//                "N", "cblas_ms", "cpu_os2", "neon_os2", "cpu/cblas", "neon/cblas");
//         printf("%s\n", std::string(60,'-').c_str());
//     } else {
//         printf("# end_to_end s=%u\n", s);
//         printf("N,cblas_ms,cpu_os2_ms,neon_os2_ms,gflops_cblas,gflops_neon\n");
//     }

//     for (size_t N : {256, 512, 1024, 2048}) {
//         const size_t m=N, n=N, k=N;
//         std::vector<double> A(m*k), B(k*n), C_cblas(m*n,0), C_cpu(m*n,0), C_neon(m*n,0);
//         for (auto& v:A) v=U(rng);
//         for (auto& v:B) v=U(rng);

//         double t_cblas = median_ms([&]{
//             std::fill(C_cblas.begin(),C_cblas.end(),0.0);
//             cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
//                 (int)m,(int)n,(int)k, 1.0,
//                 A.data(),(int)k, B.data(),(int)n,
//                 0.0, C_cblas.data(),(int)n);
//         });

//         double t_cpu = median_ms([&]{
//             std::fill(C_cpu.begin(),C_cpu.end(),0.0);
//             oz2::cpu::gemm_os2_fp64(m,n,k,
//                 A.data(),k, B.data(),n, C_cpu.data(),n,
//                 s, 1.0,0.0, true);
//         });

//         double t_neon = median_ms([&]{
//             std::fill(C_neon.begin(),C_neon.end(),0.0);
//             oz2::sme::gemm_os2_fp64_sme(m,n,k,
//                 A.data(),k, B.data(),n, C_neon.data(),n,
//                 s, 1.0,0.0, true);
//         });

//         double err_cpu  = rel_err(m*n, C_cblas.data(), C_cpu.data());
//         double err_neon = rel_err(m*n, C_cblas.data(), C_neon.data());
//         (void)err_cpu; (void)err_neon;  // used in verbose mode

//         if (!csv) {
//             printf("%-6zu  %-10.2f  %-10.2f  %-10.2f  %-8.1fx  %-8.1fx\n",
//                    N, t_cblas, t_cpu, t_neon,
//                    t_cpu/t_cblas, t_neon/t_cblas);
//         } else {
//             printf("%zu,%.3f,%.3f,%.3f,%.2f,%.2f\n",
//                    N, t_cblas, t_cpu, t_neon,
//                    gflops(m,n,k,t_cblas), gflops(m,n,k,t_neon));
//         }
//         fflush(stdout);
//     }

//     // ── Section 3: part-by-part breakdown for N=1024 ─────────
//     if (!csv) {
//         printf("\n");
//         printf("╔══════════════════════════════════════════════════════╗\n");
//         printf("║  Part breakdown: N=1024, s=%u                        ║\n", s);
//         printf("╚══════════════════════════════════════════════════════╝\n\n");

//         const size_t N=1024, m=N, n=N, k=N;
//         std::vector<double> A(m*k),B(k*n);
//         for(auto& v:A) v=U(rng);
//         for(auto& v:B) v=U(rng);

//         const size_t lda8i=k, ldb8i=k;
//         const size_t sizeA8i=lda8i*m, sizeB8i=ldb8i*n;
//         const unsigned table_idx=s-2;

//         std::vector<int8_t>  A8i(s*sizeA8i), B8i(s*sizeB8i);
//         std::vector<int16_t> sftA(m), sftB(n);

//         // Part1 cpu
//         double t_p1_cpu = median_ms([&]{
//             oz2::cpu::fast::scaling_fast_fp64(
//                 oz2::CublasOperation::N, oz2::CublasOperation::N,
//                 m,n,k,s, A.data(),k, A8i.data(),lda8i,sizeA8i,sftA.data(),
//                 B.data(),n, B8i.data(),ldb8i,sizeB8i,sftB.data(),
//                 table_idx,false,false);
//         });
//         // Part1 neon
//         double t_p1_neon = median_ms([&]{
//             oz2::neon::fast::scaling_fast_neon(
//                 oz2::CublasOperation::N, oz2::CublasOperation::N,
//                 m,n,k,s, A.data(),k, A8i.data(),lda8i,sizeA8i,sftA.data(),
//                 B.data(),n, B8i.data(),ldb8i,sizeB8i,sftB.data(),
//                 table_idx,false,false);
//         });

//         // Total end-to-end
//         std::vector<double> C(m*n,0);
//         double t_total_cpu = median_ms([&]{
//             std::fill(C.begin(),C.end(),0.0);
//             oz2::cpu::gemm_os2_fp64(m,n,k,A.data(),k,B.data(),n,C.data(),n,s,1.0,0.0,true);
//         });
//         double t_total_neon = median_ms([&]{
//             std::fill(C.begin(),C.end(),0.0);
//             oz2::sme::gemm_os2_fp64_sme(m,n,k,A.data(),k,B.data(),n,C.data(),n,s,1.0,0.0,true);
//         });

//         printf("Part 1 (scaling):\n");
//         printf("  cpu_scaling:  %7.1f ms\n", t_p1_cpu);
//         printf("  neon_scaling: %7.1f ms  (%.2fx speedup)\n",
//                t_p1_neon, t_p1_cpu/t_p1_neon);
//         printf("\nEnd-to-end:\n");
//         printf("  cpu_os2:      %7.1f ms\n", t_total_cpu);
//         printf("  neon_os2:     %7.1f ms  (%.2fx speedup)\n",
//                t_total_neon, t_total_cpu/t_total_neon);
//         printf("\nPart1 fraction:\n");
//         printf("  cpu:   Part1 = %.1f%%\n", 100.0*t_p1_cpu/t_total_cpu);
//         printf("  neon:  Part1 = %.1f%%\n", 100.0*t_p1_neon/t_total_neon);
//     }

//     return 0;
// }


// =============================================================================
// bench_final.cpp — 完整 Benchmark + 正确性测试套件
// =============================================================================
//
// 测试矩阵：
//   正确性：所有实现结果与 cblas_dgemm 对比误差
//   性能：Part1串行 / Part1并行 / Part2各后端 / 端到端 全部组合
//
// 编译：
//   clang++ -std=c++17 -O3 -march=armv9-a+sme \
//       bench_final.cpp sme_gemm_v3.s \
//       -framework Accelerate -I. -I../common -o bench_final && ./bench_final
//
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <chrono>
#include <vector>
#include <random>
#include <cmath>
#include <numeric>
#include <string>

#ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
#else
    #include <cblas.h>
#endif

// 包含完整实现
#include "../src/common/ozaki_traits.hpp"
// #include "../src/common/ozaki_math.hpp"
#include "../src/cpu/cpu_scaling_fast_parallel.hpp"
#include "../src/cpu/cpu_scaling_accu_parallel.hpp"
//#include "../src/cpu/cpu_gemm_os2_multi.cpp"
#include "../src/cpu/cpu_conv32i_2_8i.cpp"
#include "../src/cpu/cpu_inverse_scaling.cpp"
#include "../src/cpu/cpu_gemm_os2_final.hpp"



using namespace oz2::cpu;
using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;

static inline int get_svl() {
    int s = 0; __asm__ volatile("rdsvl %[s], #1" : [s]"=r"(s)); return s;
}

// =============================================================================
// 工具函数
// =============================================================================

static void rand_matrix(std::vector<double>& M, double lo, double hi, uint64_t seed = 42) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> d(lo, hi);
    for (auto& v : M) v = d(rng);
}

// 计算 max |C_test[i] - C_ref[i]| / max(1, |C_ref[i]|)
static double max_rel_err(const std::vector<double>& test,
                          const std::vector<double>& ref) {
    double e = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = std::abs(ref[i]);
        double d = std::abs(test[i] - ref[i]);
        e = std::max(e, (r > 1.0) ? d / r : d);
    }
    return e;
}

// 标准 cblas_dgemm 参考
static void dgemm_ref(size_t m, size_t n, size_t k,
                      const std::vector<double>& A,
                      const std::vector<double>& B,
                      std::vector<double>& C) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)m, (int)n, (int)k,
                1.0, A.data(), (int)k, B.data(), (int)n,
                0.0, C.data(), (int)n);
}

// 对 gemm_os2_fp64_final 的简单包装
static void os2_run(
    size_t m, size_t n, size_t k,
    const std::vector<double>& A, const std::vector<double>& B,
    std::vector<double>& C,
    unsigned s, bool fastmode, bool parallel,
    oz2::cpu::GemmBackend backend,
    std::vector<int8_t>* cB = nullptr, bool* bv = nullptr
) {
    C.assign(m * n, 0.0);
    oz2::cpu::gemm_os2_fp64_final(
        m, n, k,
        A.data(), k, B.data(), n, C.data(), n,
        s, 1.0, 0.0, fastmode, parallel, backend, cB, bv);
}

// benchmark 一个 lambda，返回平均毫秒
template <typename F>
static double bench(F&& f, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) f();
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) f();
    return Ms(Clock::now() - t0).count() / iters;
}

// =============================================================================
// 测试1：正确性验证（OS II vs cblas_dgemm，误差应 < 1e-10）
// =============================================================================
static void test_correctness() {
    printf("\n");
    printf("══════════════════════════════════════════════════════════\n");
    printf("  测试1：正确性验证（OS II各后端 vs cblas_dgemm）\n");
    printf("══════════════════════════════════════════════════════════\n");
    printf("  判定标准：max_rel_err < 1e-10（等价于完整 FP64 精度）\n\n");

    const unsigned S = 14;
    const bool FASTMODE = true;

    struct Case { size_t m, n, k; const char* desc; };
    Case cases[] = {
        {64,   64,   64,   "小矩阵"},
        {256,  256,  256,  "中矩阵"},
        {1024, 1024, 1024, "大矩阵"},
        {512,  768,  640,  "非方阵"},
        {16,   16,   16,   "最小对齐"},
    };

    struct Config { const char* name; bool parallel; GemmBackend be; };
    Config cfgs[] = {
        {"Serial+SCALAR",    false, GemmBackend::SCALAR},
        {"Serial+SME",       false, GemmBackend::SME},
        {"Parallel+SME",     true,  GemmBackend::SME},
        {"Parallel+CBLAS",   true,  GemmBackend::CBLAS},
        {"Parallel+SME_PRE", true,  GemmBackend::SME_PREPACK_B},
    };

    int total = 0, passed = 0;
    for (auto& c : cases) {
        std::vector<double> A(c.m * c.k), B(c.k * c.n);
        std::vector<double> C_ref(c.m * c.n), C_test(c.m * c.n);
        rand_matrix(A, -1.0, 1.0);
        rand_matrix(B, -1.0, 1.0);
        dgemm_ref(c.m, c.n, c.k, A, B, C_ref);

        printf("  [%s %zux%zux%zu]\n", c.desc, c.m, c.n, c.k);
        for (auto& cfg : cfgs) {
            std::vector<int8_t> cB; bool bv = false;
            os2_run(c.m, c.n, c.k, A, B, C_test,
                    S, FASTMODE, cfg.parallel, cfg.be, &cB, &bv);
            double err = max_rel_err(C_test, C_ref);
            bool ok = err < 1e-10;
            printf("    %-22s  err=%.2e  [%s]\n",
                   cfg.name, err, ok ? "PASS ✅" : "FAIL ❌");
            ++total; if (ok) ++passed;
        }
        printf("\n");
    }
    printf("  结果：%d / %d PASS\n", passed, total);
}

// =============================================================================
// 测试2：精度验证（不同模数 s 下的 OS II 精度）
// =============================================================================
static void test_precision() {
    printf("\n");
    printf("══════════════════════════════════════════════════════════\n");
    printf("  测试2：精度 vs 模数 s（OS II 精度收敛验证）\n");
    printf("══════════════════════════════════════════════════════════\n");
    printf("  矩阵规模：256×256×256，fast 模式，SME 后端\n\n");

    const size_t M = 256, N = 256, K = 256;
    std::vector<double> A(M*K), B(K*N), C_ref(M*N), C_test(M*N);
    rand_matrix(A, -1.0, 1.0);
    rand_matrix(B, -1.0, 1.0);
    dgemm_ref(M, N, K, A, B, C_ref);

    printf("  %-8s  %-14s  %s\n", "模数 s", "max_rel_err", "精度评价");
    printf("  %-8s  %-14s  %s\n", "------", "-----------", "--------");

    for (unsigned s : {2u, 4u, 6u, 8u, 10u, 12u, 14u}) {
        os2_run(M, N, K, A, B, C_test, s, true, true, GemmBackend::SME);
        double err = max_rel_err(C_test, C_ref);
        const char* eval;
        if      (err < 1e-15) eval = "超 FP64 精度";
        else if (err < 1e-10) eval = "FP64 精度 ✅";
        else if (err < 1e-6)  eval = "FP32 精度";
        else                  eval = "精度不足";
        printf("  %-8u  %-14.2e  %s\n", s, err, eval);
    }
}

// =============================================================================
// 测试3：Part1 并行加速比
// =============================================================================
static void bench_part1() {
    printf("\n");
    printf("══════════════════════════════════════════════════════════\n");
    printf("  测试3：Part1 Scaling 串行 vs 并行\n");
    printf("══════════════════════════════════════════════════════════\n\n");

    const unsigned S = 14;
    // 直接测量 Part1（只测 scaling，不跑 Part2/3+4）
    // 通过 skip_scalA=false, skip_scalB=false，然后计时整个 scaling_fast_fp64

    printf("%-14s  %10s  %10s  %8s\n",
           "规模", "串行(ms)", "并行(ms)", "加速比");
    printf("%-14s  %10s  %10s  %8s\n",
           "----", "--------", "--------", "------");

    struct Case { size_t m, n, k; int wu, it; };
    Case cases[] = {
        {128,  128,  128,  5, 50},
        {256,  256,  256,  5, 30},
        {512,  512,  512,  3, 15},
        {1024, 1024, 1024, 2,  5},
    };

    for (auto& c : cases) {
        std::vector<double> A(c.m*c.k), B(c.k*c.n);
        rand_matrix(A, -1.0, 1.0); rand_matrix(B, -1.0, 1.0);

        const size_t sA = c.m*c.k, sB = c.n*c.k;
        std::vector<int8_t>  A8i(S*sA), B8i(S*sB);
        std::vector<int16_t> sftA(c.m), sftB(c.n);
        const unsigned table_idx = S - 2;

        double ms_ser = bench([&]{
            oz2::cpu::fast::scaling_fast_fp64(
                oz2::CublasOperation::N, oz2::CublasOperation::N,
                c.m, c.n, c.k, S,
                A.data(), c.k, A8i.data(), c.k, sA, sftA.data(),
                B.data(), c.n, B8i.data(), c.k, sB, sftB.data(),
                table_idx, false, false);
        }, c.wu, c.it);

        double ms_par = bench([&]{
            oz2::cpu::fast::scaling_fast_fp64_parallel(
                oz2::CublasOperation::N, oz2::CublasOperation::N,
                c.m, c.n, c.k, S,
                A.data(), c.k, A8i.data(), c.k, sA, sftA.data(),
                B.data(), c.n, B8i.data(), c.k, sB, sftB.data(),
                table_idx, false, false);
        }, c.wu, c.it);

        char label[24];
        snprintf(label, sizeof(label), "%zux%zux%zu", c.m, c.n, c.k);
        printf("%-14s  %10.2f  %10.2f  %7.1f×\n",
               label, ms_ser, ms_par, ms_ser / ms_par);
    }
}

// =============================================================================
// 测试4：端到端完整对比（所有组合）
// =============================================================================
static void bench_e2e() {
    printf("\n");
    printf("══════════════════════════════════════════════════════════\n");
    printf("  测试4：端到端性能（Part1并行 + Part2各后端）\n");
    printf("══════════════════════════════════════════════════════════\n\n");

    const unsigned S = 14;
    const bool FASTMODE = true;

    // 行头
    printf("%-14s %12s %12s %12s %12s %12s\n",
           "规模",
           "Ser+SCALAR", "Par+SCALAR",
           "Par+CBLAS",  "Par+SME",  "Par+SME+preB");
    printf("%-14s %12s %12s %12s %12s %12s\n",
           "----",
           "----------", "----------",
           "---------",  "-------",  "------------");

    struct Case { size_t m, n, k; int wu_s, it_s, wu_f, it_f; };
    Case cases[] = {
        {64,   64,   64,   3, 20, 5, 200},
        {128,  128,  128,  3, 10, 5, 100},
        {256,  256,  256,  2,  5, 5,  30},
        {512,  512,  512,  1,  3, 3,  10},
        {1024, 1024, 1024, 1,  2, 2,   3},
    };

    for (auto& c : cases) {
        std::vector<double> A(c.m*c.k), B(c.k*c.n), C(c.m*c.n);
        rand_matrix(A, -1.0, 1.0); rand_matrix(B, -1.0, 1.0);

        std::vector<int8_t> cB; bool bv = false;

        auto run = [&](bool par, GemmBackend be, int wu, int it) {
            return bench([&]{
                bv = false;  // 每次重置（含 prepack 开销）
                os2_run(c.m, c.n, c.k, A, B, C, S, FASTMODE, par, be, &cB, &bv);
            }, wu, it);
        };

        double ms_ss  = run(false, GemmBackend::SCALAR,       c.wu_s, c.it_s);
        double ms_ps  = run(true,  GemmBackend::SCALAR,       c.wu_s, c.it_s);
        double ms_pc  = run(true,  GemmBackend::CBLAS,        c.wu_f, c.it_f);
        double ms_sm  = run(true,  GemmBackend::SME,          c.wu_f, c.it_f);
        double ms_smp = run(true,  GemmBackend::SME_PREPACK_B,c.wu_f, c.it_f);

        char label[24];
        snprintf(label, sizeof(label), "%zux%zux%zu", c.m, c.n, c.k);
        printf("%-14s %12.2f %12.2f %12.3f %12.3f %12.3f\n",
               label, ms_ss, ms_ps, ms_pc, ms_sm, ms_smp);
    }

    // 加速比行（相对于串行标量）
    printf("\n  （括号内为相对 Ser+SCALAR 的加速比，1024×1024 参考）\n");
    {
        const size_t M=1024, N=1024, K=1024;
        std::vector<double> A(M*K), B(K*N), C(M*N);
        rand_matrix(A,-1.0,1.0); rand_matrix(B,-1.0,1.0);
        std::vector<int8_t> cB; bool bv=false;

        // 仅测2次均值，避免太慢
        double ms_ss  = bench([&]{ bv=false; os2_run(M,N,K,A,B,C,S,true,false,GemmBackend::SCALAR, &cB,&bv); }, 1, 2);
        double ms_sm  = bench([&]{ bv=false; os2_run(M,N,K,A,B,C,S,true,true, GemmBackend::SME,    &cB,&bv); }, 1, 3);
        double ms_smp = bench([&]{ bv=false; os2_run(M,N,K,A,B,C,S,true,true, GemmBackend::SME_PREPACK_B,&cB,&bv); }, 1, 3);

        printf("\n  Ser+SCALAR:          %.1f ms\n", ms_ss);
        printf("  Par+SME:             %.1f ms  (%.1f× vs Ser+SCALAR)\n", ms_sm,  ms_ss/ms_sm);
        printf("  Par+SME+preB:        %.1f ms  (%.1f× vs Ser+SCALAR)\n", ms_smp, ms_ss/ms_smp);
    }
}

// =============================================================================
// 测试5：Part1 内部开销拆解（sft计算 vs 量化写出）
// =============================================================================
static void bench_part1_breakdown() {
    printf("\n");
    printf("══════════════════════════════════════════════════════════\n");
    printf("  测试5：Part1 内部拆解（1024×1024）\n");
    printf("══════════════════════════════════════════════════════════\n\n");

    const size_t M=1024, K=1024, N=1024;
    const unsigned S=14, table_idx=S-2;
    std::vector<double> A(M*K), B(K*N);
    rand_matrix(A,-1.0,1.0); rand_matrix(B,-1.0,1.0);
    const size_t sA=M*K, sB=N*K;
    std::vector<int8_t>  A8i(S*sA), B8i(S*sB);
    std::vector<int16_t> sftA(M), sftB(N);

    // 只做 scalingA（跳过 B）
    double ms_A = bench([&]{
        oz2::cpu::fast::scaling_fast_fp64_parallel(
            oz2::CublasOperation::N, oz2::CublasOperation::N,
            M, N, K, S,
            A.data(), K, A8i.data(), K, sA, sftA.data(),
            B.data(), N, B8i.data(), K, sB, sftB.data(),
            table_idx, false, true);  // skip_scalB=true
    }, 2, 5);

    // 只做 scalingB（跳过 A）
    double ms_B = bench([&]{
        oz2::cpu::fast::scaling_fast_fp64_parallel(
            oz2::CublasOperation::N, oz2::CublasOperation::N,
            M, N, K, S,
            A.data(), K, A8i.data(), K, sA, sftA.data(),
            B.data(), N, B8i.data(), K, sB, sftB.data(),
            table_idx, true, false);  // skip_scalA=true
    }, 2, 5);

    // A+B 串行
    double ms_ser = bench([&]{
        oz2::cpu::fast::scaling_fast_fp64(
            oz2::CublasOperation::N, oz2::CublasOperation::N,
            M, N, K, S,
            A.data(), K, A8i.data(), K, sA, sftA.data(),
            B.data(), N, B8i.data(), K, sB, sftB.data(),
            table_idx, false, false);
    }, 2, 5);

    // A+B 并行
    double ms_par = bench([&]{
        oz2::cpu::fast::scaling_fast_fp64_parallel(
            oz2::CublasOperation::N, oz2::CublasOperation::N,
            M, N, K, S,
            A.data(), K, A8i.data(), K, sA, sftA.data(),
            B.data(), N, B8i.data(), K, sB, sftB.data(),
            table_idx, false, false);
    }, 2, 5);

    printf("  scalingA 独立:   %.2f ms\n", ms_A);
    printf("  scalingB 独立:   %.2f ms\n", ms_B);
    printf("  A+B 串行:        %.2f ms  (= %.2f + %.2f + 调度)\n",
           ms_ser, ms_A, ms_B);
    printf("  A+B 并行(4路):   %.2f ms\n", ms_par);
    printf("  实测加速比:      %.1f×\n", ms_ser / ms_par);
    printf("  理论上限(min(A,B)×2):  %.1f×\n",
           ms_ser / std::max(ms_A, ms_B));
}

// =============================================================================
// main
// =============================================================================
int main() {
    printf("══════════════════════════════════════════════════════════\n");
    printf("  OS II 完整性能测试套件\n");
    printf("  Apple M4 | SVL=%d bytes | 14模数\n", get_svl());
    printf("══════════════════════════════════════════════════════════\n");

    test_correctness();     // 1. 正确性
    test_precision();       // 2. 精度 vs 模数
    bench_part1();          // 3. Part1 并行加速比
    bench_e2e();            // 4. 端到端全组合
    bench_part1_breakdown();// 5. Part1 内部拆解

    printf("\n══════ 测试完成 ══════\n\n");
    return 0;
}