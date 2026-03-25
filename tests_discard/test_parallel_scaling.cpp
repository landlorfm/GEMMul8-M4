// test_parallel_scaling.cpp
//
// Correctness test: parallel Part1 scaling must produce
// bit-identical output to the serial reference for every (m,n,k,s).
//
// Compile (same flags as the main project):
//   clang++ -std=c++17 -O3 -march=armv8-a+simd \
//     test_parallel_scaling.cpp \
//     ../src/neon/neon_os2_fp64.cpp \
//     ../src/neon/neon_scaling_fast.cpp \
//     ../src/neon/neon_part2_gemm.cpp \
//     ../src/cpu/cpu_scaling_fast.cpp \
//     ../src/cpu/cpu_scaling_accu.cpp \
//     ../src/cpu/cpu_conv32i_2_8i.cpp \
//     ../src/cpu/cpu_inverse_scaling.cpp \
//     -framework Accelerate -I../common -I. -o test_parallel_scaling
//
// Run:
//   ./test_parallel_scaling

#include "../src/neon/neon_os2_fp64.hpp"
#include "../src/neon/neon_scaling_fast.hpp"
#include "../src/cpu/cpu_scaling_fast.hpp"
#include "../src/common/ozaki_traits.hpp"
#include "../src/common/table.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <cassert>

#ifdef __APPLE__
#  include <dispatch/dispatch.h>
#endif

// ── Timing ───────────────────────────────────────────────────
template<typename Fn>
static double median_ms(Fn&& fn, int warmup=3, int reps=7) {
    for (int i=0;i<warmup;++i) fn();
    std::vector<double> t(reps);
    for (int i=0;i<reps;++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        t[i] = std::chrono::duration<double,std::milli>(t1-t0).count();
    }
    std::sort(t.begin(),t.end());
    return t[reps/2];
}

// ── Helpers copied from neon_os2_int8.cpp ───────────────────
// (Re-declared here to test the helpers in isolation)
extern "C++" {

namespace oz2 { namespace neon {

void scaling_fast_neon(
    CublasOperation op_A, CublasOperation op_B,
    size_t m, size_t n, size_t k, unsigned num_moduli,
    const double* A, size_t lda,
    int8_t* A8i, size_t lda8i, size_t incA8i, int16_t* sftA,
    const double* B, size_t ldb,
    int8_t* B8i, size_t ldb8i, size_t incB8i, int16_t* sftB,
    unsigned table_idx,
    bool skip_scalA, bool skip_scalB);

}} // namespace oz2::neon

} // extern "C++"

// ── Serial reference scaling ─────────────────────────────────
static void ref_scaling(
    size_t m, size_t n, size_t k, unsigned s, unsigned table_idx,
    const double* A, size_t lda,
    int8_t* A8i, size_t lda8i, size_t sizeA8i, int16_t* sftA,
    const double* B, size_t ldb,
    int8_t* B8i, size_t ldb8i, size_t sizeB8i, int16_t* sftB)
{
    oz2::neon::scaling_fast_neon(
        oz2::CublasOperation::N, oz2::CublasOperation::N,
        m, n, k, s,
        A, lda, A8i, lda8i, sizeA8i, sftA,
        B, ldb, B8i, ldb8i, sizeB8i, sftB,
        table_idx, false, false);
}

// ── Parallel scaling (4-way) ─────────────────────────────────
static void par_scaling(
    size_t m, size_t n, size_t k, unsigned s, unsigned table_idx,
    const double* A, size_t lda,
    int8_t* A8i_par, size_t lda8i, size_t sizeA8i, int16_t* sftA_par,
    const double* B, size_t ldb,
    int8_t* B8i_par, size_t ldb8i, size_t sizeB8i, int16_t* sftB_par)
{
#ifdef __APPLE__
    const size_t half_m = m / 2;
    const size_t half_n = n / 2;
    dispatch_queue_t q   = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_group_t grp = dispatch_group_create();

    dispatch_group_async(grp, q, ^{
        oz2::neon::scaling_fast_neon(
            oz2::CublasOperation::N, oz2::CublasOperation::N,
            half_m, n, k, s,
            A,                   lda, A8i_par,                lda8i, sizeA8i, sftA_par,
            nullptr, 0, nullptr, 0, 0, nullptr,
            table_idx, false, true);
    });
    dispatch_group_async(grp, q, ^{
        oz2::neon::scaling_fast_neon(
            oz2::CublasOperation::N, oz2::CublasOperation::N,
            m - half_m, n, k, s,
            A    + half_m * lda,   lda,
            A8i_par  + half_m * lda8i,  lda8i, sizeA8i,
            sftA_par + half_m,
            nullptr, 0, nullptr, 0, 0, nullptr,
            table_idx, false, true);
    });
    dispatch_group_async(grp, q, ^{
        oz2::neon::scaling_fast_neon(
            oz2::CublasOperation::N, oz2::CublasOperation::N,
            0, half_n, k, s,
            nullptr, 0, nullptr, 0, 0, nullptr,
            B,                   ldb,
            B8i_par,             ldb8i, sizeB8i, sftB_par,
            table_idx, true, false);
    });
    dispatch_group_async(grp, q, ^{
        oz2::neon::scaling_fast_neon(
            oz2::CublasOperation::N, oz2::CublasOperation::N,
            0, n - half_n, k, s,
            nullptr, 0, nullptr, 0, 0, nullptr,
            B    + half_n,             ldb,
            B8i_par  + half_n * ldb8i, ldb8i, sizeB8i,
            sftB_par + half_n,
            table_idx, true, false);
    });
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    dispatch_release(grp);
#else
    ref_scaling(m,n,k,s,table_idx,
        A,lda,A8i_par,lda8i,sizeA8i,sftA_par,
        B,ldb,B8i_par,ldb8i,sizeB8i,sftB_par);
#endif
}

// ── Test case ─────────────────────────────────────────────────
struct Case {
    const char* name;
    size_t m, n, k;
    unsigned s;
};

static bool run_case(const Case& tc) {
    const size_t m = tc.m, n = tc.n, k = tc.k;
    const unsigned s = tc.s;
    const unsigned table_idx = s - 2;
    const size_t lda = k, ldb = n;   // row-major
    const size_t lda8i = k, ldb8i = k;
    const size_t sizeA8i = lda8i * m;
    const size_t sizeB8i = ldb8i * n;

    // Random inputs
    std::mt19937_64 rng(42 + m * 1000 + n + k + s);
    std::uniform_real_distribution<double> dist(-1e6, 1e6);

    std::vector<double> A(m*k), B(k*n);
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    // Reference (serial)
    std::vector<int8_t>  A8i_ref(s * sizeA8i, 0), B8i_ref(s * sizeB8i, 0);
    std::vector<int16_t> sftA_ref(m, 0), sftB_ref(n, 0);
    ref_scaling(m, n, k, s, table_idx,
        A.data(), lda,
        A8i_ref.data(), lda8i, sizeA8i, sftA_ref.data(),
        B.data(), ldb,
        B8i_ref.data(), ldb8i, sizeB8i, sftB_ref.data());

    // Parallel
    std::vector<int8_t>  A8i_par(s * sizeA8i, 0), B8i_par(s * sizeB8i, 0);
    std::vector<int16_t> sftA_par(m, 0), sftB_par(n, 0);
    par_scaling(m, n, k, s, table_idx,
        A.data(), lda,
        A8i_par.data(), lda8i, sizeA8i, sftA_par.data(),
        B.data(), ldb,
        B8i_par.data(), ldb8i, sizeB8i, sftB_par.data());

    // Compare sftA
    int sftA_bad = 0;
    for (size_t i = 0; i < m; ++i)
        if (sftA_ref[i] != sftA_par[i]) ++sftA_bad;

    // Compare sftB
    int sftB_bad = 0;
    for (size_t i = 0; i < n; ++i)
        if (sftB_ref[i] != sftB_par[i]) ++sftB_bad;

    // Compare A8i (all s planes)
    int A8i_bad = 0;
    for (size_t i = 0; i < s * sizeA8i; ++i)
        if (A8i_ref[i] != A8i_par[i]) ++A8i_bad;

    // Compare B8i (all s planes)
    int B8i_bad = 0;
    for (size_t i = 0; i < s * sizeB8i; ++i)
        if (B8i_ref[i] != B8i_par[i]) ++B8i_bad;

    bool ok = (sftA_bad == 0 && sftB_bad == 0 &&
               A8i_bad  == 0 && B8i_bad  == 0);

    printf("  [%-18s] m=%-5zu n=%-5zu k=%-5zu s=%-2u  %s",
           tc.name, m, n, k, s, ok ? "PASS" : "FAIL");
    if (!ok) {
        printf("  sftA=%d sftB=%d A8i=%d B8i=%d",
               sftA_bad, sftB_bad, A8i_bad, B8i_bad);
    }
    printf("\n");
    return ok;
}

int main() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  Parallel Part1 scaling — correctness verification        ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    printf("── Correctness ────────────────────────────────────────────\n\n");

    Case cases[] = {
        // Edge cases
        {"tiny_s4",      16,   16,   16,   4},
        {"tiny_s14",     16,   16,   16,  14},
        {"small_128",   128,  128,  128,   8},
        {"small_rect",   64,  256,  128,  10},
        // Main use cases
        {"m256_s8",     256,  256,  256,   8},
        {"m256_s14",    256,  256,  256,  14},
        {"m512_s14",    512,  512,  512,  14},
        {"m1024_s14", 1024, 1024, 1024,  14},
        // Non-square
        {"rect_256x512",256,  512,  256,  14},
        {"rect_512x256",512,  256,  512,  14},
        // Odd sizes (not power-of-2)
        {"odd_300",     300,  300,  300,  14},
        {"odd_501",     501,  501,  501,   8},
    };

    int total = 0, passed = 0;
    for (auto& tc : cases) {
        ++total;
        if (run_case(tc)) ++passed;
    }

    printf("\n  %d / %d passed\n", passed, total);
    if (passed != total) {
        printf("\n  CORRECTNESS FAILURES — do not benchmark.\n\n");
        return 1;
    }

    // ── Performance ─────────────────────────────────────────
    printf("\n── Performance: Part1 only (N=1024, s=14) ─────────────────\n\n");

    const size_t N = 1024;
    const unsigned s = 14;
    const unsigned ti = s - 2;
    const size_t lda=N, ldb=N, lda8i=N, ldb8i=N;
    const size_t sA = lda8i * N, sB = ldb8i * N;

    std::mt19937_64 rng2(99);
    std::uniform_real_distribution<double> d2(-1e6, 1e6);
    std::vector<double>  A(N*N), B(N*N);
    for (auto& x : A) x = d2(rng2);
    for (auto& x : B) x = d2(rng2);
    std::vector<int8_t>  A8i(s*sA), B8i(s*sB);
    std::vector<int16_t> sftA(N), sftB(N);

    double t_ser = median_ms([&]{
        ref_scaling(N, N, N, s, ti,
            A.data(), lda, A8i.data(), lda8i, sA, sftA.data(),
            B.data(), ldb, B8i.data(), ldb8i, sB, sftB.data());
    });
    printf("  serial  Part1: %6.1f ms\n", t_ser);

    double t_par = median_ms([&]{
        par_scaling(N, N, N, s, ti,
            A.data(), lda, A8i.data(), lda8i, sA, sftA.data(),
            B.data(), ldb, B8i.data(), ldb8i, sB, sftB.data());
    });
    printf("  4-way‖  Part1: %6.1f ms  speedup=%.2fx\n",
           t_par, t_ser / t_par);

    printf("\n  Expected: ~4× speedup (4 P-cores fully utilised)\n");
    printf("  Part1 was %.0f%% of end-to-end (%.0f / ~121ms)\n",
           t_ser / 121.0 * 100.0, t_ser);

    double total_old = t_ser + 36.4 + 10.0;
    double total_new = t_par + 36.4 + 10.0;
    printf("\n  End-to-end N=1024 estimate:\n");
    printf("    Before parallel Part1: ~%.0f ms (%.0fx cblas)\n",
           total_old, total_old / 5.44);
    printf("    After  parallel Part1: ~%.0f ms (%.0fx cblas)\n",
           total_new, total_new / 5.44);

    printf("\n");
    return 0;
}