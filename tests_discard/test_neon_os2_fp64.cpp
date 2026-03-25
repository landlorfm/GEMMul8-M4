// tests/test_neon_os2_int8.cpp
//
// 端到端正确性验证：
//   oz2::neon::gemm_os2_neon  vs  oz2::cpu::gemm_os2_fp64
//
// 编译：
//   clang++ -std=c++17 -O2 -march=armv8-a+simd \
//       src/neon/neon_int8_gemm.cpp \
//       src/neon/tile_pipeline.cpp \
//       src/neon/neon_os2_fp64.cpp \
//       src/neon/neon_part2_gemm.cpp \
//       src/neon/neon_scaling_fast.cpp \
//       src/neon/neon_scaling_accu.cpp \
//       src/cpu/cpu_gemm_os2_origin.cpp \
//       src/cpu/cpu_scaling_fast.cpp \
//       src/cpu/cpu_scaling_accu.cpp \
//       src/cpu/cpu_conv32i_2_8i.cpp \
//       src/cpu/cpu_inverse_scaling.cpp \
//       tests/test_neon_os2_fp64.cpp \
//       -I include \
//       -framework Accelerate \
//       -o test_os2 && ./test_os2

#include "../src/neon/neon_os2_fp64.hpp"
#include "../src/cpu/cpu_gemm_os2_origin.hpp"

#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>

#ifdef __APPLE__
#  include <Accelerate/Accelerate.h>
#else
#  include <cblas.h>
#endif

// ── Generate random double matrix ────────────────────────────
static void rand_matrix(std::vector<double>& M,
                        size_t rows, size_t cols,
                        std::mt19937& rng,
                        double lo = -1.0, double hi = 1.0) {
    M.resize(rows * cols);
    std::uniform_real_distribution<double> d(lo, hi);
    for (auto& v : M) v = d(rng);
}

// ── Relative Frobenius error ─────────────────────────────────
static double rel_frob_error(const std::vector<double>& ref,
                             const std::vector<double>& test) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = ref[i] - test[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 0) ? std::sqrt(num / den) : std::sqrt(num);
}

// ── Single test case ─────────────────────────────────────────
struct TestResult {
    bool   pass;
    double rel_err;
    double ms_neon;
    double ms_cpu;
};

static TestResult run_test(
    const char* name,
    size_t m, size_t n, size_t k,
    unsigned num_moduli,
    bool fastmode,
    double tol,
    unsigned seed = 42
) {
    std::mt19937 rng(seed);
    std::vector<double> A, B;
    rand_matrix(A, m, k, rng);
    rand_matrix(B, k, n, rng);   // B stored as k×n, but accessed n×k after scaling

    // Note: cpu_gemm_os2_origin takes B as k×n (standard GEMM convention)
    // The scaling function transposes B internally.
    // We pass B with ldb=n.

    std::vector<double> C_cpu (m * n, 0.0);
    std::vector<double> C_neon(m * n, 0.0);

    // CPU reference
    auto t0 = std::chrono::high_resolution_clock::now();
    oz2::cpu::gemm_os2_fp64(
        m, n, k,
        A.data(), k,
        B.data(), n,
        C_cpu.data(), n,
        num_moduli, 1.0, 0.0, fastmode
    );
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_cpu = std::chrono::duration<double,std::milli>(t1-t0).count();

    // NEON implementation
    auto t2 = std::chrono::high_resolution_clock::now();
    oz2::neon::gemm_os2_neon(
        m, n, k,
        A.data(), k,
        B.data(), n,
        C_neon.data(), n,
        num_moduli, 1.0, 0.0, fastmode
    );
    auto t3 = std::chrono::high_resolution_clock::now();
    double ms_neon = std::chrono::duration<double,std::milli>(t3-t2).count();

    double err = rel_frob_error(C_cpu, C_neon);
    bool pass = (err < tol);

    printf("[%s] m=%-5zu n=%-5zu k=%-5zu s=%-2u %s  "
           "rel_err=%.2e  cpu=%.1fms  neon=%.1fms  %s\n",
           name, m, n, k, num_moduli,
           fastmode ? "fast" : "accu",
           err,
           ms_cpu, ms_neon,
           pass ? "PASS" : "FAIL");

    return {pass, err, ms_neon, ms_cpu};
}

int main() {
    printf("=== neon_os2_int8 end-to-end tests ===\n");
    printf("Comparing oz2::neon vs oz2::cpu (relative Frobenius error)\n\n");

    int total = 0, passed = 0;
    // Tolerance: NEON and CPU use identical integer ops,
    // differences only from block-boundary handling → should be ~0
    // Use 1e-10 as a generous threshold for floating-point CRT path.
    const double TOL = 1e-10;

    auto T = [&](const char* n, size_t m, size_t nc, size_t k,
                 unsigned s, bool fast, unsigned seed = 42) {
        auto r = run_test(n, m, nc, k, s, fast, TOL, seed);
        ++total; passed += r.pass;
    };

    // ── Small matrices: smoke test ──
    T("tiny_fast",    16,  16,  16,  4, true);
    T("tiny_accu",    16,  16,  16,  4, false);

    // ── Medium: typical benchmark sizes ──
    T("m256_s8_fast",  256, 256, 256,  8, true);
    T("m256_s14_fast", 256, 256, 256, 14, true);
    T("m256_s8_accu",  256, 256, 256,  8, false);

    // ── s=7 boundary (P_is_double switch) ──
    T("s7_fast",  64,  64, 128,  7, true);
    T("s8_fast",  64,  64, 128,  8, true);   // first double2 path

    // ── Non-square ──
    T("rect_fast", 128, 256, 64, 10, true);
    T("rect_accu", 128, 256, 64, 10, false);

    // ── Larger: verify cache layout correctness ──
    T("m512_s14",  512, 512, 512, 14, true);
    T("m1024_s14",  1024, 1024, 1024, 14, true);
    T("m4096_s14",  4096, 4096, 4096, 14, true);

    // ── alpha/beta passthrough ──
    {
        ++total;
        size_t m=64, n=64, k=64; unsigned s=8;
        std::mt19937 rng(99);
        std::vector<double> A(m*k), B(k*n);
        std::uniform_real_distribution<double> d(-1,1);
        for (auto& v:A) v=d(rng);
        for (auto& v:B) v=d(rng);

        std::vector<double> C_cpu(m*n,1.0), C_neon(m*n,1.0);
        oz2::cpu::gemm_os2_fp64(m,n,k,A.data(),k,B.data(),n,
                                C_cpu.data(),n,s,2.0,3.0,true);
        oz2::neon::gemm_os2_neon(m,n,k,A.data(),k,B.data(),n,
                                 C_neon.data(),n,s,2.0,3.0,true);
        double err = rel_frob_error(C_cpu, C_neon);
        bool ok = (err < TOL);
        printf("[alpha_beta] alpha=2 beta=3  rel_err=%.2e  %s\n",err,ok?"PASS":"FAIL");
        passed += ok;
    }

    printf("\n=== Results: %d/%d passed ===\n", passed, total);

    // ── Precision analysis vs cblas_dgemm ────────────────────
    // (only if all correctness tests passed)
    if (passed == total) {
        printf("\n=== Precision vs cblas_dgemm (s sweep) ===\n");
        printf("m=n=k=256, fastmode=true\n");
        printf("%4s  %12s\n", "s", "rel_err");

        size_t m=256, n=256, k=256;
        std::mt19937 rng(7);
        std::vector<double> A(m*k), B(k*n), C_cblas(m*n,0.0), C_neon(m*n);
        std::uniform_real_distribution<double> d(-1,1);
        for (auto& v:A) v=d(rng);
        for (auto& v:B) v=d(rng);

        // cblas reference
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (long)m, (long)n, (long)k,
                    1.0, A.data(), (long)k,
                         B.data(), (long)n,
                    0.0, C_cblas.data(), (long)n);

        for (unsigned s : {4u,6u,8u,10u,12u,14u,16u,18u,20u}) {
            std::fill(C_neon.begin(), C_neon.end(), 0.0);
            oz2::neon::gemm_os2_neon(m,n,k,A.data(),k,B.data(),n,
                                     C_neon.data(),n,s,1.0,0.0,true);
            printf("%4u  %12.3e\n", s, rel_frob_error(C_cblas, C_neon));
        }
    }

    return (passed == total) ? 0 : 1;
}