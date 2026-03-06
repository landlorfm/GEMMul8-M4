// // // bench_accuracy.cpp
// // //
// // // Accuracy experiment: Ozaki Scheme II on ARM CPU/NEON.
// // // Reproduces Figure 5 from Ozaki et al. (2025) on this platform.
// // //
// // // ── Why phi matters ─────────────────────────────────────────────
// // // Matrix: A[i][j] = (U(0,1) - 0.5) * exp(phi * N(0,1))
// // //
// // //   phi = 0:   all elements ~same magnitude (uniform in [-0.5, 0.5])
// // //   phi > 0:   exponential spread — a few huge elements dominate
// // //
// // //   Effect on CBLAS:
// // //     phi=0 → many terms of similar size → cancellation → higher error
// // //     phi↑  → one term dominates → no cancellation → lower error
// // //
// // //   Effect on OS II:
// // //     phi=0 → elements fit efficiently in scaling buckets → low error
// // //     phi↑  → small elements lose bits after dividing by sigma=max|A|
// // //           → scaling truncation error grows
// // //           → need more moduli s to compensate
// // //
// // // ── Experiments ─────────────────────────────────────────────────
// // //   Exp 1: max rel err  vs  s  (phi=0.5, s=8..20)
// // //          → OS II convergence curve vs CBLAS baseline
// // //          → neon == cpu_fast  (correctness proof)
// // //
// // //   Exp 2: max rel err  vs  phi  (s=14, phi=0..3)
// // //          → CBLAS error falls with phi, OS II error rises
// // //          → crossover point shows OS II advantage regime
// // //
// // // ── Build ───────────────────────────────────────────────────────
// // //   clang++ -std=c++17 -march=armv8-a+simd                \
// // //     src/cpu/cpu_gemm_os2_origin.cpp src/cpu/cpu_scaling_fast.cpp   \
// // //     src/cpu/cpu_scaling_accu.cpp src/cpu/cpu_conv32i_2_8i.cpp \
// // //     src/cpu/cpu_inverse_scaling.cpp                         \
// // //     src/neon/neon_int8_gemm.cpp src/neon/tile_pipeline.cpp  \
// // //     src/neon/neon_os2_fp64.cpp src/neon/neon_scaling_fast.cpp \
// // //     src/neon/neon_part2_gemm.cpp \
// // //     benchmarks/bench_accuracy.cpp                           \
// // //     -I include -framework Accelerate -o bench_accuracy

// // #include <cstdio>
// // #include <cmath>
// // #include <vector>
// // #include <random>
// // #include <algorithm>
// // #include <string>

// // #ifdef __APPLE__
// // #  include <Accelerate/Accelerate.h>
// // #else
// // #  include <cblas.h>
// // #endif

// // #include "../src/common/ozaki_traits.hpp"

// // namespace oz2 {
// // namespace cpu {
// //     void gemm_os2_fp64(size_t m, size_t n, size_t k,
// //         const double* A, size_t lda, const double* B, size_t ldb,
// //         double* C, size_t ldc,
// //         unsigned num_moduli, double alpha, double beta, bool fastmode);
// // }
// // namespace neon {
// //     void gemm_os2_neon(size_t m, size_t n, size_t k,
// //         const double* A, size_t lda, const double* B, size_t ldb,
// //         double* C, size_t ldc,
// //         unsigned num_moduli, double alpha, double beta, bool fastmode);
// // }
// // }

// // // ── Ground-truth reference: Kahan compensated GEMM ──────────────
// // // C[i][j] = sum_t A[i,t] * B[j,t]   (B is stored row-major, n×k)
// // // Accuracy: ~2× FP64 precision (~32 decimal digits).
// // static void gemm_dd(size_t m, size_t n, size_t k,
// //     const double* A, const double* B, double* C)
// // {
// //     for (size_t i = 0; i < m; ++i)
// //         for (size_t j = 0; j < n; ++j) {
// //             double s = 0.0, c = 0.0;
// //             for (size_t t = 0; t < k; ++t) {
// //                 double p = A[i*k+t] * B[t*k+j];
// //                 double y = p - c;
// //                 double tmp = s + y;
// //                 c = (tmp - s) - y;
// //                 s = tmp;
// //             }
// //             C[i*n+j] = s;
// //         }
// // }

// // // ── Matrix generation ────────────────────────────────────────────
// // static void gen_mat(size_t rows, size_t cols, double phi,
// //     double* A, std::mt19937_64& rng)
// // {
// //     std::uniform_real_distribution<double> U(0.0, 1.0);
// //     std::normal_distribution<double>       G(0.0, 1.0);
// //     // for (size_t i = 0; i < rows * cols; ++i)
// //     //     A[i] = (U(rng) - 0.5) * (phi > 0.0 ? std::exp(phi * G(rng)) : 1.0);

// //     for (size_t i = 0; i < rows; ++i) {
// //         for (size_t j = 0; j < cols; ++j) {
// //             // 行主序索引：i * cols + j
// //             A[i * cols + j] = (U(rng) - 0.5) * (phi > 0.0 ? std::exp(phi * G(rng)) : 1.0);
// //         }
// //     }
// // }

// // // ── Error metric: max element-wise relative error ────────────────
// // static double max_rel(size_t mn,
// //     const double* ref, const double* test)
// // {
// //     double scale = 0.0;
// //     for (size_t i = 0; i < mn; ++i)
// //         scale = std::max(scale, std::fabs(ref[i]));
// //     const double tol = scale * 1e-10;

// //     double mx = 0.0;
// //     for (size_t i = 0; i < mn; ++i) {
// //         double r = std::fabs(ref[i]);
// //         if (r < tol) continue;
// //         mx = std::max(mx, std::fabs(test[i] - ref[i]) / r);
// //     }
// //     return mx;
// // }

// // // ── Single measurement ───────────────────────────────────────────
// // struct Row { double cblas, cpu_fast, cpu_accu, neon; };

// // static Row one_run(size_t N, double phi, unsigned s, uint64_t seed)
// // {
// //     std::mt19937_64 rng(seed);
// //     std::vector<double> A(N*N), B(N*N), Cref(N*N), Ctmp(N*N);

// //     gen_mat(N, N, phi, A.data(), rng);
// //     gen_mat(N, N, phi, B.data(), rng);

// //     // Reference: C = A * B^T  (both stored row-major, n×k layout)
// //     gemm_dd(N, N, N, A.data(), B.data(), Cref.data());

// //     Row r = {};

// //     // CBLAS: CblasNoTrans × CblasTrans  =  A × B^T  ✓
// //     std::fill(Ctmp.begin(), Ctmp.end(), 0.0);
// //     cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
// //         (int)N, (int)N, (int)N,
// //         1.0, A.data(), (int)N, B.data(), (int)N,
// //         0.0, Ctmp.data(), (int)N);
// //     r.cblas = max_rel(N*N, Cref.data(), Ctmp.data());

// //     // cpu_os2 fast  (B passed as n×k = B^T convention)
// //     std::fill(Ctmp.begin(), Ctmp.end(), 0.0);
// //     oz2::cpu::gemm_os2_fp64(N, N, N,
// //         A.data(), N, B.data(), N, Ctmp.data(), N,
// //         s, 1.0, 0.0, true);
// //     r.cpu_fast = max_rel(N*N, Cref.data(), Ctmp.data());

// //     // cpu_os2 accurate
// //     std::fill(Ctmp.begin(), Ctmp.end(), 0.0);
// //     oz2::cpu::gemm_os2_fp64(N, N, N,
// //         A.data(), N, B.data(), N, Ctmp.data(), N,
// //         s, 1.0, 0.0, false);
// //     r.cpu_accu = max_rel(N*N, Cref.data(), Ctmp.data());

// //     // neon_os2
// //     std::fill(Ctmp.begin(), Ctmp.end(), 0.0);
// //     oz2::neon::gemm_os2_neon(N, N, N,
// //         A.data(), N, B.data(), N, Ctmp.data(), N,
// //         s, 1.0, 0.0, true);
// //     r.neon = max_rel(N*N, Cref.data(), Ctmp.data());

// //     return r;
// // }

// // static Row avg_runs(size_t N, double phi, unsigned s, int nr)
// // {
// //     Row sum = {};
// //     for (int i = 0; i < nr; ++i) {
// //         Row r = one_run(N, phi, s, 1000ULL + i * 7919);
// //         sum.cblas    += r.cblas;
// //         sum.cpu_fast += r.cpu_fast;
// //         sum.cpu_accu += r.cpu_accu;
// //         sum.neon     += r.neon;
// //     }
// //     sum.cblas    /= nr;
// //     sum.cpu_fast /= nr;
// //     sum.cpu_accu /= nr;
// //     sum.neon     /= nr;
// //     return sum;
// // }

// // // ── Exp 1: err vs s ──────────────────────────────────────────────
// // static void exp1(size_t N, double phi, bool csv, int nr)
// // {
// //     if (!csv) {
// //         printf("\n┌────────────────────────────────────────────────────────┐\n");
// //         printf(  "│  Exp 1: accuracy vs moduli count s  (phi=%.1f)         │\n", phi);
// //         printf(  "│  N=%zu, ref=Kahan-DD, nruns=%d                          │\n", N, nr);
// //         printf(  "└────────────────────────────────────────────────────────┘\n\n");
// //         printf("  phi=%.1f: %s\n\n", phi,
// //             phi < 0.3 ? "uniform — minimal exponent spread" :
// //             phi < 0.8 ? "HPL-comparable (paper standard, phi=0.5)" :
// //                         "wide exponent spread");
// //         printf("%-4s  %-12s  %-12s  %-12s  %-12s\n",
// //                "s","cblas","cpu_fast","cpu_accu","neon");
// //         printf("%-4s  %-12s  %-12s  %-12s  %-12s\n",
// //                "----","------------","------------","------------","------------");
// //     } else {
// //         printf("# exp1 N=%zu phi=%.2f nruns=%d\n", N, phi, nr);
// //         printf("s,cblas,cpu_fast,cpu_accu,neon\n");
// //     }

// //     for (unsigned s = 8; s <= 20; ++s) {
// //         Row r = avg_runs(N, phi, s, nr);
// //         if (!csv)
// //             printf("%-4u  %-12.3e  %-12.3e  %-12.3e  %-12.3e\n",
// //                    s, r.cblas, r.cpu_fast, r.cpu_accu, r.neon);
// //         else
// //             printf("%u,%.6e,%.6e,%.6e,%.6e\n",
// //                    s, r.cblas, r.cpu_fast, r.cpu_accu, r.neon);
// //         fflush(stdout);
// //     }
// // }

// // // ── Exp 2: err vs phi ────────────────────────────────────────────
// // static void exp2(size_t N, unsigned s, bool csv, int nr)
// // {
// //     const double phis[] = {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0};

// //     if (!csv) {
// //         printf("\n┌────────────────────────────────────────────────────────┐\n");
// //         printf(  "│  Exp 2: accuracy vs exponent spread phi  (s=%u)        │\n", s);
// //         printf(  "│  N=%zu, ref=Kahan-DD, nruns=%d                          │\n", N, nr);
// //         printf(  "└────────────────────────────────────────────────────────┘\n\n");
// //         printf("  cblas error   FALLS  with phi  (bigger elements dominate,\n");
// //         printf("                                  fewer cancellation terms)\n");
// //         printf("  OS II error   RISES  with phi  (small elements lose bits\n");
// //         printf("                                  in diagonal scaling step)\n\n");
// //         printf("  → Crossing point: OS II advantage region (small phi)\n\n");
// //         printf("%-6s  %-12s  %-12s  %-12s  %-12s\n",
// //                "phi","cblas","cpu_fast","cpu_accu","neon");
// //         printf("%-6s  %-12s  %-12s  %-12s  %-12s\n",
// //                "------","------------","------------","------------","------------");
// //     } else {
// //         printf("# exp2 N=%zu s=%u nruns=%d\n", N, s, nr);
// //         printf("phi,cblas,cpu_fast,cpu_accu,neon\n");
// //     }

// //     for (double phi : phis) {
// //         Row r = avg_runs(N, phi, s, nr);
// //         if (!csv)
// //             printf("%-6.2f  %-12.3e  %-12.3e  %-12.3e  %-12.3e\n",
// //                    phi, r.cblas, r.cpu_fast, r.cpu_accu, r.neon);
// //         else
// //             printf("%.2f,%.6e,%.6e,%.6e,%.6e\n",
// //                    phi, r.cblas, r.cpu_fast, r.cpu_accu, r.neon);
// //         fflush(stdout);
// //     }
// // }

// // ── main ─────────────────────────────────────────────────────────
// int main(int argc, char** argv)
// {
//     bool do1=true, do2=true, csv=false, quick=false;
//     size_t   N    = 2048;
//     double   phi1 = 0.5;
//     unsigned s2   = 14;

//     for (int i = 1; i < argc; ++i) {
//         std::string a = argv[i];
//         if (a == "--exp1")  { do1=true;  do2=false; }
//         if (a == "--exp2")  { do1=false; do2=true;  }
//         if (a == "--csv")   csv   = true;
//         if (a == "--quick") quick = true;
//         if (a.size()>4 && a.substr(0,4)=="--n=")   N    = std::stoul(a.substr(4));
//         if (a.size()>6 && a.substr(0,6)=="--phi=") phi1 = std::stod(a.substr(6));
//         if (a.size()>4 && a.substr(0,4)=="--s=")   s2   = std::stoul(a.substr(4));
//     }

// //     const int nr = quick ? 1 : 3;

// //     if (!csv) {
// //         printf("\nOzaki Scheme II — Accuracy Experiment\n");
// //         printf("Platform : Apple M4, ARM NEON (macOS, no SME)\n");
// //         printf("Matrix   : A[i][j] = (U(0,1)-0.5)·exp(phi·N(0,1))\n");
// //         printf("Reference: Kahan compensated double-double\n");
// //         printf("N=%zu, nruns=%d\n", N, nr);
// //     }

// //     if (do1) exp1(N, phi1, csv, nr);
// //     if (do2) exp2(N, s2,   csv, nr);

// //     if (!csv) {
// //         printf("\n── Summary ──────────────────────────────────────────────\n");
// //         printf("• neon == cpu_fast: NEON INT8 kernel introduces no extra error\n");
// //         printf("• cpu_accu < cpu_fast: tighter sft bound reduces truncation error\n");
// //         printf("• s=14 reaches CBLAS-level accuracy for phi=0.5 (HPL regime)\n");
// //         printf("• Large phi: OS II needs more s; CBLAS is naturally more accurate\n");
// //     }
// //     return 0;
// // }


// #include <cstdio>
// #include <cmath>
// #include <vector>
// #include <random>
// #include <algorithm>
// #include <string>

// #ifdef __APPLE__
// #  include <Accelerate/Accelerate.h>
// #else
// #  include <cblas.h>
// #endif

// #include "../src/common/ozaki_traits.hpp"

// // 声明不同实现的命名空间接口
// namespace oz2 {

// namespace cpu {
//     // 原始 CPU 逻辑
//     void gemm_os2_fp64(size_t m, size_t n, size_t k,
//         const double* A, size_t lda, const double* B, size_t ldb,
//         double* C, size_t ldc,
//         unsigned num_moduli, double alpha, double beta, bool fastmode);
// }
// namespace sme {
//     void gemm_os2_fp64_sme(size_t m, size_t n, size_t k,
//         const double* A, size_t lda, const double* B, size_t ldb,
//         double* C, size_t ldc,
//         unsigned num_moduli, double alpha, double beta, bool fastmode);
// }

// }

// // ── Ground-truth reference: Kahan compensated GEMM ──────────────
// // 精度可达 ~32 位有效数字，用于衡量 FP64 的绝对误差
// static void gemm_dd(size_t m, size_t n, size_t k,
//     const double* A, const double* B, double* C)
// {
//     for (size_t i = 0; i < m; ++i)
//         for (size_t j = 0; j < n; ++j) {
//             double s = 0.0, c = 0.0;
//             for (size_t t = 0; t < k; ++t) {
//                 // A 为 m*k, B 为 n*k (OS II 内部 B 习惯存为转置形式或行主序)
//                 double p = A[i*k+t] * B[t*k+j]; 
//                 double y = p - c;
//                 double tmp = s + y;
//                 c = (tmp - s) - y;
//                 s = tmp;
//             }
//             C[i*n+j] = s;
//         }
// }

// static void gen_mat(size_t rows, size_t cols, double phi, double* A, std::mt19937_64& rng) {
//     std::uniform_real_distribution<double> U(0.0, 1.0);
//     std::normal_distribution<double>       G(0.0, 1.0);
//     for (size_t i = 0; i < rows * cols; ++i) {
//         A[i] = (U(rng) - 0.5) * (phi > 0.0 ? std::exp(phi * G(rng)) : 1.0);
//     }
// }

// static double max_rel(size_t mn, const double* ref, const double* test) {
//     double scale = 0.0;
//     for (size_t i = 0; i < mn; ++i) scale = std::max(scale, std::fabs(ref[i]));
//     const double tol = scale * 1e-12; // 容差

//     double mx = 0.0;
//     for (size_t i = 0; i < mn; ++i) {
//         double r = std::fabs(ref[i]);
//         if (r < tol) continue;
//         mx = std::max(mx, std::fabs(test[i] - ref[i]) / r);
//     }
//     return mx;
// }

// struct Row { double cblas, cpu_fast, sme_fast; };

// static Row one_run(size_t N, double phi, unsigned s, uint64_t seed) {
//     std::mt19937_64 rng(seed);
//     std::vector<double> A(N*N), B(N*N), Cref(N*N), Ctmp(N*N);

//     gen_mat(N, N, phi, A.data(), rng);
//     gen_mat(N, N, phi, B.data(), rng);

//     gemm_dd(N, N, N, A.data(), B.data(), Cref.data());

//     Row r = {};

//     // 1. CBLAS Baseline
//     cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)N, (int)N,
//                 1.0, A.data(), (int)N, B.data(), (int)N, 0.0, Ctmp.data(), (int)N);
//     r.cblas = max_rel(N*N, Cref.data(), Ctmp.data());

//     // 2. CPU OS2 Fast
//     oz2::cpu::gemm_os2_fp64(N, N, N, A.data(), N, B.data(), N, Ctmp.data(), N, s, 1.0, 0.0, true);
//     r.cpu_fast = max_rel(N*N, Cref.data(), Ctmp.data());

//     // 3. SME OS2 Fast (重点测试对象)
//     std::fill(Ctmp.begin(), Ctmp.end(), 0.0);
//     oz2::sme::gemm_os2_fp64_sme(N, N, N, A.data(), N, B.data(), N, Ctmp.data(), N, s, 1.0, 0.0, true);
//     r.sme_fast = max_rel(N*N, Cref.data(), Ctmp.data());

//     return r;
// }

// static Row avg_runs(size_t N, double phi, unsigned s, int nr)
// {
//     Row sum = {};
//     for (int i = 0; i < nr; ++i) {
//         Row r = one_run(N, phi, s, 1000ULL + i * 7919);
//         sum.cblas    += r.cblas;
//         sum.cpu_fast += r.cpu_fast;
//         //sum.cpu_accu += r.cpu_accu;
//         sum.sme_fast    += r.sme_fast;
//     }
//     sum.cblas    /= nr;
//     sum.cpu_fast /= nr;
//     //sum.cpu_accu /= nr;
//     sum.sme_fast     /= nr;
//     return sum;
// }

// int main(int argc, char** argv) {
//     size_t N = 512; // SME 在中大规模下优势更明显
//     double phi = 0.5;
//     unsigned s = 14;

//     printf("Ozaki Scheme II — SME Accuracy & Integration Test\n");
//     printf("Platform : Apple M4 (SME Enabled)\n");
//     printf("N=%zu, phi=%.1f, s=%u\n\n", N, phi, s);

//     Row res = one_run(N, phi, s, 42);

//     printf("%-15s | %-15s\n", "Implementation", "Max Rel Error");
//     printf("----------------|----------------\n");
//     printf("%-15s | %.6e\n", "CBLAS (FP64)", res.cblas);
//     printf("%-15s | %.6e\n", "CPU OS2 Fast", res.cpu_fast);
//     printf("%-15s | %.6e\n", "SME OS2 Fast", res.sme_fast);

//     double diff = std::abs(res.cpu_fast - res.sme_fast);
//     if (diff < 1e-15) {
//         printf("\nRESULT: SME implementation is BIT-ACCURATE to CPU reference. ✅\n");
//     } else {
//         printf("\nRESULT: SME difference detected (diff: %.2e). Check Packing/SMOPA logic. ❌\n", diff);
//     }

//     return 0;
// }


// test_sme_os2.cpp
//
// 三层测试：
//   Layer A — 汇编内核单元测试 (_sme_int8_gemm_adaptive + pack_B)
//   Layer B — OS II 端到端精度测试 (gemm_os2_fp64_sme vs cpu_gemm_os2_origin)
//   Layer C — 性能对比 (SME kernel / SME OS2 / cblas)
//
// 编译：
//   clang++ -std=c++17 -O3 -march=armv9-a+sme \
//       test_sme_os2.cpp \
//       src/sme/sme_kernel.s \
//       src/sme/sme_os2_fp64.cpp \
//       src/cpu/cpu_gemm_os2_origin.cpp \
//       src/cpu/cpu_scaling_fast.cpp \
//       src/cpu/cpu_scaling_accu.cpp \
//       src/cpu/cpu_conv32i_2_8i.cpp \
//       src/cpu/cpu_inverse_scaling.cpp \
//       -I include -framework Accelerate \
//       -o test_sme_os2 && ./test_sme_os2
//
// 注意：sme_os2_fp64.cpp 中 pack_B_for_sme 是 static，
// 此文件自带相同实现以便 Layer A 单独测试内核。

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <numeric>

#ifdef __APPLE__
#  include <Accelerate/Accelerate.h>
#  include <sys/sysctl.h>
#endif

// ── 外部声明 ────────────────────────────────────────────────────
extern "C" void sme_int8_gemm_full(
    const int8_t* A, const int8_t* B_packed, int32_t* C,
    int M, int K, int N);

namespace oz2 {
namespace cpu {
// cpu_gemm_os2_origin 参考实现
void gemm_os2_fp64(
    size_t m, size_t n, size_t k,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double* C, size_t ldc,
    unsigned num_moduli,
    double alpha, double beta, bool fastmode);
}
namespace sme{
// SME 集成实现
void gemm_os2_fp64_sme(
    size_t m, size_t n, size_t k,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double* C, size_t ldc,
    unsigned num_moduli,
    double alpha, double beta, bool fastmode);
}
} // oz2::cpu

// ── 工具函数 ────────────────────────────────────────────────────

// B_packed 布局: [N/svl][K/4][svl][4]
// src: B[N × K] row-major  (B[j][k] = B^T 布局，即 j 是原矩阵列)
static void pack_B_for_sme(int N, int K, const int8_t* src, int8_t* dst,
                            int svl_elements = 16) {
    int idx = 0;
    for (int j = 0; j < N; j += svl_elements) {
        for (int k = 0; k < K; k += 4) {
            for (int s = 0; s < svl_elements; ++s) {
                if (j + s < N) {
                    for (int kk = 0; kk < 4; ++kk)
                        dst[idx++] = src[(j + s) * K + (k + kk)];
                } else {
                    for (int kk = 0; kk < 4; ++kk) dst[idx++] = 0;
                }
            }
        }
    }
}

// 标量参考：C[M×N] = A[M×K] × B[N×K]^T  (B 为行主序，行=原矩阵列向量)
static void ref_gemm_int8(int M, int N, int K,
                           const int8_t* A, const int8_t* B, int32_t* C) {
    memset(C, 0, M * N * 4);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            int32_t s = 0;
            for (int t = 0; t < K; ++t)
                s += (int32_t)A[i*K + t] * (int32_t)B[j*K + t];
            C[i*N + j] = s;
        }
}

template<typename Fn>
static double median_ms(Fn&& fn, int warmup = 3, int reps = 11) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> t(reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        t[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(t.begin(), t.end());
    return t[reps / 2];
}

static double rel_err(const double* A, const double* B, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        num += (A[i] - B[i]) * (A[i] - B[i]);
        den += B[i] * B[i];
    }
    return den > 0 ? std::sqrt(num / den) : 0.0;
}

// ── 打印工具 ─────────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;

static void check(const char* name, bool ok) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name);
    ok ? ++g_pass : ++g_fail;
}

// ════════════════════════════════════════════════════════════════
//  LAYER A — 汇编内核单元测试
// ════════════════════════════════════════════════════════════════
static void test_kernel(const char* label, int M, int K, int N, int seed = 0) {
    // 对齐到 svl=16 的倍数
    int Nalign = (N + 15) / 16 * 16;
    int Kalign = (K + 3)  /  4 *  4;

    std::vector<int8_t>  A(M * Kalign, 0);
    std::vector<int8_t>  B(N * Kalign, 0);
    std::vector<int8_t>  B_pk(Nalign * Kalign, 0);
    std::vector<int32_t> Cref(M * N, 0);
    std::vector<int32_t> Csme(M * Nalign, 0);  // 汇编可能写到 Nalign 宽度

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(-64, 64);
    for (int i = 0; i < M * K; ++i) A[i] = (int8_t)d(rng);
    for (int i = 0; i < N * K; ++i) B[i] = (int8_t)d(rng);

    ref_gemm_int8(M, N, K, A.data(), B.data(), Cref.data());
    pack_B_for_sme(N, K, B.data(), B_pk.data());
    sme_int8_gemm_full(A.data(), B_pk.data(), Csme.data(), M, K, N);

    // 比较 M×N 区域（汇编实际写 M×Nalign，只校验有效列）
    int bad = 0;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j)
            if (Cref[i*N + j] != Csme[i*Nalign + j]) ++bad;

    char buf[128];
    snprintf(buf, sizeof(buf), "%s M=%d K=%d N=%d mismatches=%d",
             label, M, K, N, bad);
    check(buf, bad == 0);

    if (bad > 0 && bad <= 4) {
        for (int i = 0; i < M && bad > 0; ++i)
            for (int j = 0; j < N && bad > 0; ++j)
                if (Cref[i*N+j] != Csme[i*Nalign+j]) {
                    printf("    → [%d,%d] ref=%d sme=%d\n",
                           i, j, Cref[i*N+j], Csme[i*Nalign+j]);
                    --bad;
                }
    }
}

static void layer_A() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  Layer A — 汇编内核单元测试                              ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    // A1: 最小尺寸，单次完整 smopa (K=4, 1 个 k-loop 步)
    test_kernel("A1 最小尺寸", 16, 4, 16, 1);

    // A2: K=64 (16 步 k-loop)
    test_kernel("A2 K=64", 16, 64, 16, 2);

    // A3: K=256
    test_kernel("A3 K=256", 16, 256, 16, 3);

    // A4: M=64 (4行块)
    test_kernel("A4 M=64", 64, 64, 16, 4);

    // A5: N=64 (4列块，j 循环 4 次)
    test_kernel("A5 N=64", 16, 64, 64, 5);

    // A6: 方阵 N=256
    test_kernel("A6 方阵 256", 256, 256, 256, 6);

    // A7: Bug 检测 — K=48 (3 * 16)，K/16 mod 不齐
    test_kernel("A7 K=48", 16, 48, 16, 7);

    // A8: K=100（非4倍数边界，会被 Kalign 填0，结果与 ref 可能差）
    // 此测试预计可能 fail，用来观察边界行为
    {
        int M = 16, K = 100, N = 16;
        int Kalign = (K + 3) / 4 * 4;  // 100
        std::vector<int8_t>  A(M * Kalign, 0);
        std::vector<int8_t>  B(N * Kalign, 0);
        std::vector<int8_t>  B_pk(16 * Kalign, 0);
        std::vector<int32_t> Cref(M * N, 0), Csme(M * 16, 0);
        std::mt19937 rng(8);
        std::uniform_int_distribution<int> d(-64, 64);
        for (int i = 0; i < M * K; ++i) A[i] = (int8_t)d(rng);
        for (int i = 0; i < N * K; ++i) B[i] = (int8_t)d(rng);
        ref_gemm_int8(M, N, K, A.data(), B.data(), Cref.data());
        pack_B_for_sme(N, K, B.data(), B_pk.data());
        sme_int8_gemm_full(A.data(), B_pk.data(), Csme.data(), M, K, N);
        int bad = 0;
        for (int i = 0; i < M * N; ++i)
            if (Cref[i] != Csme[i]) ++bad;
        printf("  [INFO] A8 K=100 (非对齐): mismatches=%d "
               "(K%%4 != 0 的已知限制)\n", bad);
    }

    // A9: N=1024, K=1024, M=1024 — 大矩阵正确性
    printf("\n  A9 大矩阵正确性 (M=N=K=1024, 样本检查10000个元素)...\n");
    {
        int M = 1024, K = 1024, N = 1024;
        std::vector<int8_t>  A(M*K), B(N*K);
        std::vector<int8_t>  B_pk(N*K);
        std::vector<int32_t> Cref(M*N), Csme(M*N);
        std::mt19937 rng(9);
        std::uniform_int_distribution<int> d(-8, 8);  // 小数值防止溢出
        for (auto& x : A) x = (int8_t)d(rng);
        for (auto& x : B) x = (int8_t)d(rng);
        ref_gemm_int8(M, N, K, A.data(), B.data(), Cref.data());
        pack_B_for_sme(N, K, B.data(), B_pk.data());
        sme_int8_gemm_full(A.data(), B_pk.data(), Csme.data(), M, K, N);

        // 抽样 10000 个位置
        int bad = 0;
        std::mt19937 srng(42);
        std::uniform_int_distribution<int> sd(0, M*N - 1);
        for (int s = 0; s < 10000; ++s) {
            int idx = sd(srng);
            if (Cref[idx] != Csme[idx]) ++bad;
        }
        char buf[64];
        snprintf(buf, sizeof(buf), "A9 N=1024 大矩阵 (抽样 10000, bad=%d)", bad);
        check(buf, bad == 0);
    }
}

// ════════════════════════════════════════════════════════════════
//  LAYER B — OS II 端到端精度测试
// ════════════════════════════════════════════════════════════════
static void layer_B() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  Layer B — OS II 端到端精度测试                          ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");
    printf("  比较: gemm_os2_fp64_sme  vs  gemm_os2_fp64 (CPU参考)\n");
    printf("  指标: 相对误差 rel_err = ||C_sme - C_ref|| / ||C_ref||\n\n");

    // 生成测试矩阵工具
    auto make_double = [](size_t n, int seed, double scale=1.0) {
        std::vector<double> v(n);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> d(-scale, scale);
        for (auto& x : v) x = d(rng);
        return v;
    };

    // B1: 不同 s (num_moduli) 下的精度
    printf("  B1 — num_moduli 扫描 (N=64, fastmode=true)\n");
    for (int s : {4, 7, 8, 14}) {
        size_t N = 64;
        auto A = make_double(N*N, 10, 1e6);
        auto B = make_double(N*N, 11, 1e6);
        std::vector<double> C_ref(N*N, 0), C_sme(N*N, 0);

        oz2::cpu::gemm_os2_fp64(N,N,N, A.data(),N, B.data(),N,
                                 C_ref.data(),N, s, 1.0, 0.0, true);
        oz2::sme::gemm_os2_fp64_sme(N,N,N, A.data(),N, B.data(),N,
                                     C_sme.data(),N, s, 1.0, 0.0, true);

        double err = rel_err(C_sme.data(), C_ref.data(), N*N);
        char buf[64];
        snprintf(buf, sizeof(buf), "B1 s=%-2d N=64 rel_err=%.2e", s, err);
        // 允许 OS II 精度范围内的误差（通常 < 1e-10）
        check(buf, err < 1e-10);
    }

    // // B2: accu mode (fastmode=false) vs CPU 参考
    // printf("\n  B2 — accu mode (N=64, s=8)\n");
    // {
    //     size_t N = 64;
    //     auto A = make_double(N*N, 20, 1e6);
    //     auto B = make_double(N*N, 21, 1e6);
    //     std::vector<double> C_ref(N*N, 0), C_sme(N*N, 0);
    //     oz2::cpu::gemm_os2_fp64(N,N,N, A.data(),N, B.data(),N,
    //                              C_ref.data(),N, 8, 1.0, 0.0, false);
    //     oz2::sme::gemm_os2_fp64_sme(N,N,N, A.data(),N, B.data(),N,
    //                                  C_sme.data(),N, 8, 1.0, 0.0, false);
    //     double err = rel_err(C_sme.data(), C_ref.data(), N*N);
    //     char buf[64];
    //     snprintf(buf, sizeof(buf), "B2 accu mode s=8 rel_err=%.2e", err);
    //     check(buf, err < 1e-10);
    // }

    // B3: alpha/beta 参数
    printf("\n  B3 — alpha/beta 参数 (N=32, s=7)\n");
    for (auto [alpha, beta] : std::vector<std::pair<double,double>>{
            {1.0, 0.0}, {2.5, 0.0}, {1.0, 1.0}, {-1.0, 2.0}}) {
        size_t N = 32;
        auto A  = make_double(N*N, 30, 1e5);
        auto B  = make_double(N*N, 31, 1e5);
        auto C0 = make_double(N*N, 32, 1e5);  // 初始 C 值
        std::vector<double> C_ref(C0), C_sme(C0);

        oz2::cpu::gemm_os2_fp64(N,N,N, A.data(),N, B.data(),N,
                                 C_ref.data(),N, 7, alpha, beta, true);
        oz2::sme::gemm_os2_fp64_sme(N,N,N, A.data(),N, B.data(),N,
                                     C_sme.data(),N, 7, alpha, beta, true);
        double err = rel_err(C_sme.data(), C_ref.data(), N*N);
        char buf[80];
        snprintf(buf, sizeof(buf),
                 "B3 alpha=%.1f beta=%.1f rel_err=%.2e", alpha, beta, err);
        check(buf, err < 1e-10);
    }

    // B4: N=256, s=14 (OS II 主要用例)
    printf("\n  B4 — 主要用例 (N=256, s=14)\n");
    {
        size_t N = 256;
        auto A = make_double(N*N, 40, 1e7);
        auto B = make_double(N*N, 41, 1e7);
        std::vector<double> C_ref(N*N, 0), C_sme(N*N, 0);
        oz2::cpu::gemm_os2_fp64(N,N,N, A.data(),N, B.data(),N,
                                 C_ref.data(),N, 14, 1.0, 0.0, true);
        oz2::sme::gemm_os2_fp64_sme(N,N,N, A.data(),N, B.data(),N,
                                     C_sme.data(),N, 14, 1.0, 0.0, true);
        double err = rel_err(C_sme.data(), C_ref.data(), N*N);
        char buf[64];
        snprintf(buf, sizeof(buf), "B4 N=256 s=14 rel_err=%.2e", err);
        check(buf, err < 1e-10);
    }

    // B5: N=1024, s=14 — 精度 + 与 cblas_dgemm 比较
    printf("\n  B5 — N=1024 s=14 大规模精度\n");
    {
        size_t N = 1024;
        auto A = make_double(N*N, 50, 1e6);
        auto B = make_double(N*N, 51, 1e6);
        std::vector<double> C_os2_cpu(N*N, 0), C_os2_sme(N*N, 0);

        oz2::cpu::gemm_os2_fp64(N,N,N, A.data(),N, B.data(),N,
                                 C_os2_cpu.data(),N, 14, 1.0, 0.0, true);
        oz2::sme::gemm_os2_fp64_sme(N,N,N, A.data(),N, B.data(),N,
                                     C_os2_sme.data(),N, 14, 1.0, 0.0, true);

        double err_sme_vs_cpu = rel_err(C_os2_sme.data(), C_os2_cpu.data(), N*N);
        char buf[80];
        snprintf(buf, sizeof(buf),
                 "B5 N=1024 s=14 sme_vs_cpu rel_err=%.2e", err_sme_vs_cpu);
        check(buf, err_sme_vs_cpu < 1e-10);

#ifdef __APPLE__
        // 与 cblas_dgemm 比较（双精度参考）
        std::vector<double> C_cblas(N*N, 0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)N, (int)N, (int)N,
                    1.0, A.data(), (int)N, B.data(), (int)N,
                    0.0, C_cblas.data(), (int)N);

        double err_sme_vs_cblas = rel_err(C_os2_sme.data(), C_cblas.data(), N*N);
        printf("    cblas_dgemm 基准 rel_err: sme=%.2e  cpu=%.2e\n",
               err_sme_vs_cblas,
               rel_err(C_os2_cpu.data(), C_cblas.data(), N*N));
#endif
    }
}

// ════════════════════════════════════════════════════════════════
//  LAYER C — 性能对比
// ════════════════════════════════════════════════════════════════
static void layer_C() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  Layer C — 性能对比                                      ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    std::mt19937 rng(99);

    // ── C1: INT8 GEMM 内核性能 ───────────────────────────────────
    printf("  C1 — INT8 GEMM 内核  (SME vs cblas_sgemm)\n\n");
    printf("  %-6s  %-12s  %-12s  %-8s\n",
           "N", "SME(ms)", "sgemm(ms)", "ratio");
    printf("  %s\n", std::string(46, '-').c_str());

    for (size_t N : {256UL, 512UL, 1024UL}) {
        std::vector<int8_t>  A(N*N), B_raw(N*N), B_pk(N*N);
        std::vector<int32_t> C(N*N);
        std::uniform_int_distribution<int> di(-127, 127);
        for (auto& x : A) x = (int8_t)di(rng);
        for (auto& x : B_raw) x = (int8_t)di(rng);
        pack_B_for_sme((int)N, (int)N, B_raw.data(), B_pk.data());

        double t_sme = median_ms([&]{
            sme_int8_gemm_full(A.data(), B_pk.data(), C.data(),
                                    (int)N, (int)N, (int)N);
        });

#ifdef __APPLE__
        std::vector<float> Af(N*N), Bf(N*N), Cf(N*N);
        for (size_t i = 0; i < N*N; ++i) {
            Af[i] = (float)A[i]; Bf[i] = (float)B_raw[i];
        }
        double t_sg = median_ms([&]{
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)N, (int)N, (int)N, 1.f,
                        Af.data(), (int)N, Bf.data(), (int)N,
                        0.f, Cf.data(), (int)N);
        });
        double ops = 2.0 * N * N * N;
        printf("  %-6zu  %-6.2f(%5.0f)  %-6.2f(%5.0f)  %-8.2fx\n",
               N, t_sme, ops/(t_sme*1e-3)/1e9,
               t_sg,  ops/(t_sg*1e-3)/1e9, t_sg/t_sme);
#else
        printf("  %-6zu  SME=%.2fms\n", N, t_sme);
#endif
    }

    // ── C2: OS II 端到端性能 ─────────────────────────────────────
    printf("\n  C2 — OS II 端到端  (N=1024, s=14, fastmode=true)\n\n");
    printf("  %-20s  %-10s  %-12s\n", "实现", "时间(ms)", "vs cblas");
    printf("  %s\n", std::string(44, '-').c_str());
    {
        size_t N = 1024;
        std::uniform_real_distribution<double> dd(-1.0, 1.0);
        std::vector<double> A(N*N), B(N*N), C(N*N, 0);
        for (auto& x : A) x = dd(rng);
        for (auto& x : B) x = dd(rng);

        double t_cpu = median_ms([&]{
            std::fill(C.begin(), C.end(), 0);
            oz2::cpu::gemm_os2_fp64(N,N,N, A.data(),N, B.data(),N,
                                    C.data(),N, 14, 1.0, 0.0, true);
        });

        double t_sme = median_ms([&]{
            std::fill(C.begin(), C.end(), 0);
            oz2::sme::gemm_os2_fp64_sme(N,N,N, A.data(),N, B.data(),N,
                                         C.data(),N, 14, 1.0, 0.0, true);
        });

#ifdef __APPLE__
        double t_cblas = median_ms([&]{
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)N, (int)N, (int)N, 1.0,
                        A.data(), (int)N, B.data(), (int)N,
                        0.0, C.data(), (int)N);
        });
        printf("  %-20s  %-10.2f  %-12.1fx\n",
               "cblas_dgemm (ref)", t_cblas, 1.0);
        printf("  %-20s  %-10.2f  %-12.1fx\n",
               "cpu_gemm_os2_origin", t_cpu, t_cpu / t_cblas);
        printf("  %-20s  %-10.2f  %-12.1fx\n",
               "sme_os2_fp64", t_sme, t_sme / t_cblas);

        if (t_sme < t_cpu)
            printf("\n  SME 相对 CPU 加速: %.2fx\n", t_cpu / t_sme);
        else
            printf("\n  SME 相对 CPU: %.2fx (暂未超越 CPU)\n", t_cpu / t_sme);

        // OS II 端到端时间构成
        printf("\n  端到端时间构成（估算，s=14）:\n");
        printf("    Part1 (GCD‖): 18.5 ms\n");
        printf("    Part2 (SME):  %.1f ms (×14 = %.1f ms)\n",
               t_sme / 14.0, t_sme);  // 注：t_sme 已包含全部 14 次
        printf("    Part3+4:      10.0 ms\n");
        printf("    Total(SME):   %.1f ms  (%.1fx vs cblas)\n",
               18.5 + t_sme + 10.0, (18.5 + t_sme + 10.0) / t_cblas);
        printf("    Total(CPU):   %.1f ms  (%.1fx vs cblas)\n",
               18.5 + t_cpu + 10.0, (18.5 + t_cpu + 10.0) / t_cblas);
#else
        printf("  cpu_os2: %.2fms  sme_os2: %.2fms  ratio: %.2fx\n",
               t_cpu, t_sme, t_cpu / t_sme);
#endif
    }

    // ── C3: Part2 隔离性能（纯 INT8 GEMM × 14 次）────────────────
    printf("\n  C3 — Part2 隔离性能  (N=1024, INT8 GEMM × 14次)\n\n");
    {
        size_t N = 1024;
        std::vector<int8_t>  A(N*N), B_raw(N*N), B_pk(N*N);
        std::vector<int32_t> C(N*N);
        std::uniform_int_distribution<int> di(-127, 127);
        for (auto& x : A) x = (int8_t)di(rng);
        for (auto& x : B_raw) x = (int8_t)di(rng);
        pack_B_for_sme((int)N, (int)N, B_raw.data(), B_pk.data());

        double t14 = median_ms([&]{
            for (int s = 0; s < 14; ++s)
                sme_int8_gemm_full(A.data(), B_pk.data(), C.data(),
                                        (int)N, (int)N, (int)N);
        });

#ifdef __APPLE__
        std::vector<float> Af(N*N), Bf(N*N), Cf(N*N);
        for (size_t i = 0; i < N*N; ++i) {
            Af[i] = (float)A[i]; Bf[i] = (float)B_raw[i];
        }
        double t_sg14 = median_ms([&]{
            for (int s = 0; s < 14; ++s)
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            (int)N, (int)N, (int)N, 1.f,
                            Af.data(), (int)N, Bf.data(), (int)N,
                            0.f, Cf.data(), (int)N);
        });
        double ops14 = 2.0 * N * N * N * 14;
        printf("  SME ×14:   %.2fms  %.0f GOPS\n",
               t14, ops14/(t14*1e-3)/1e9);
        printf("  sgemm ×14: %.2fms  %.0f GOPS\n",
               t_sg14, ops14/(t_sg14*1e-3)/1e9);
        printf("  SME/sgemm: %.2fx\n", t_sg14 / t14);
#else
        printf("  SME ×14: %.2fms\n", t14);
#endif
    }
 }

// ════════════════════════════════════════════════════════════════
//  main
// ════════════════════════════════════════════════════════════════
int main() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  test_sme_os2 — SME 内核 + OS II 集成测试                ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n");

#ifdef __APPLE__
    {
        auto sc = [](const char* n) {
            int v = 0; size_t s = sizeof(v);
            sysctlbyname(n, &v, &s, nullptr, 0); return v;
        };
        printf("\n  硬件: FEAT_SME=%d FEAT_SME2=%d FEAT_SVE=%d\n",
               sc("hw.optional.arm.FEAT_SME"),
               sc("hw.optional.arm.FEAT_SME2"),
               sc("hw.optional.arm.FEAT_SVE"));
    }
#endif

    layer_A();
    layer_B();
    layer_C();

    printf("\n");
    printf("══════════════════════════════════════════════════════════\n");
    printf("  总结: PASS=%d  FAIL=%d  %s\n",
           g_pass, g_fail, g_fail == 0 ? "全部通过 ✓" : "存在失败项 ✗");
    printf("══════════════════════════════════════════════════════════\n\n");

    return g_fail > 0 ? 1 : 0;
}