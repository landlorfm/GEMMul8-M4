// benchmarks/bench_os2.cpp
//
// Performance benchmark: neon_os2_int8 vs cpu_gemm_os2_origin vs cblas_dgemm
//
// Metrics:
//   - Wall time (ms), averaged over multiple runs
//   - Effective GFLOPS (2*m*n*k / time)
//   - Speedup vs cblas_dgemm
//   - Relative error vs cblas_dgemm
//
// Output: CSV to stdout (redirect to bench_results.csv)
//
// Compile:
//   clang++ -std=c++17 -O2 -march=armv8-a+simd \
//       src/neon/neon_int8_gemm.cpp \
//       src/neon/tile_pipeline.cpp \
//       src/neon/neon_os2_fp64.cpp \
//       src/neon/neon_scaling_fast.cpp \
//       src/cpu/cpu_gemm_os2_origin.cpp \
//       src/cpu/cpu_scaling_fast.cpp \
//       src/cpu/cpu_scaling_accu.cpp \
//       src/cpu/cpu_conv32i_2_8i.cpp \
//       src/cpu/cpu_inverse_scaling.cpp \
//       benchmarks/bench_os2.cpp \
//       -I include \
//       -framework Accelerate \
//       -o bench_os2

#ifdef __APPLE__
#  include <Accelerate/Accelerate.h>
#else
#  include <cblas.h>
#endif

#include "../src/neon/neon_os2_fp64.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <string>

// ── Forward declaration (no header available) ────────────────
namespace oz2 { namespace cpu {
void gemm_os2_fp64(
    size_t m, size_t n, size_t k,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double* C, size_t ldc,
    unsigned num_moduli,
    double alpha, double beta,
    bool fastmode);
}}

// ── Timing utility ───────────────────────────────────────────
// Returns median of `reps` runs in milliseconds.
template<typename Fn>
static double time_ms(Fn&& fn, int warmup = 2, int reps = 5) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times(reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(times.begin(), times.end());
    return times[reps / 2];   // median
}

// ── Relative Frobenius error ─────────────────────────────────
static double rel_err(const std::vector<double>& ref,
                      const std::vector<double>& test) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = ref[i] - test[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// ── Effective GFLOPS ─────────────────────────────────────────
static double gflops(size_t m, size_t n, size_t k, double ms) {
    return 2.0 * m * n * k / (ms * 1e-3) / 1e9;
}

// ── One benchmark row ─────────────────────────────────────────
struct Row {
    size_t   m, n, k;
    unsigned s;
    bool     fastmode;
    double   ms_cblas;
    double   ms_cpu;
    double   ms_neon;
    double   gf_cblas;
    double   gf_cpu;
    double   gf_neon;
    double   speedup_neon_vs_cblas;
    double   speedup_neon_vs_cpu;
    double   err_cpu;
    double   err_neon;
};

static Row benchmark_one(
    size_t m, size_t n, size_t k,
    unsigned s,
    bool fastmode,
    unsigned seed = 42
) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> d(-1.0, 1.0);

    std::vector<double> A(m * k), B(k * n);
    for (auto& v : A) v = d(rng);
    for (auto& v : B) v = d(rng);

    std::vector<double> C_cblas(m * n, 0.0);
    std::vector<double> C_cpu  (m * n, 0.0);
    std::vector<double> C_neon (m * n, 0.0);

    // ── cblas_dgemm ──────────────────────────────────────────
    double ms_cblas = time_ms([&] {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)m, (int)n, (int)k,
                    1.0, A.data(), (int)k,
                         B.data(), (int)n,
                    0.0, C_cblas.data(), (int)n);
    });

    // ── cpu_gemm_os2_origin ─────────────────────────────────────────
    double ms_cpu = time_ms([&] {
        std::fill(C_cpu.begin(), C_cpu.end(), 0.0);
        oz2::cpu::gemm_os2_fp64(
            m, n, k,
            A.data(), k, B.data(), n,
            C_cpu.data(), n,
            s, 1.0, 0.0, fastmode);
    });

    // ── neon_os2_int8 ────────────────────────────────────────
    double ms_neon = time_ms([&] {
        std::fill(C_neon.begin(), C_neon.end(), 0.0);
        oz2::neon::gemm_os2_neon(
            m, n, k,
            A.data(), k, B.data(), n,
            C_neon.data(), n,
            s, 1.0, 0.0, fastmode);
    });

    Row r;
    r.m = m; r.n = n; r.k = k;
    r.s = s; r.fastmode = fastmode;
    r.ms_cblas = ms_cblas;
    r.ms_cpu   = ms_cpu;
    r.ms_neon  = ms_neon;
    r.gf_cblas = gflops(m, n, k, ms_cblas);
    r.gf_cpu   = gflops(m, n, k, ms_cpu);
    r.gf_neon  = gflops(m, n, k, ms_neon);
    r.speedup_neon_vs_cblas = ms_cblas / ms_neon;
    r.speedup_neon_vs_cpu   = ms_cpu   / ms_neon;
    r.err_cpu  = rel_err(C_cblas, C_cpu);
    r.err_neon = rel_err(C_cblas, C_neon);
    return r;
}

// ── Print helpers ────────────────────────────────────────────
static void print_header_human() {
    printf("%-6s %-2s %-4s  %8s %8s %8s  %8s %8s %8s  %8s %8s  %10s %10s\n",
           "size", "s", "mode",
           "cblas(ms)", "cpu(ms)", "neon(ms)",
           "cblas_GF", "cpu_GF", "neon_GF",
           "neon/cblas", "neon/cpu",
           "err_cpu", "err_neon");
    printf("%s\n", std::string(120, '-').c_str());
}

static void print_row_human(const Row& r) {
    printf("%-6zu %-2u %-4s  %8.1f %8.1f %8.1f  %8.1f %8.1f %8.1f  %8.3fx %8.3fx  %10.2e %10.2e\n",
           r.m, r.s,
           r.fastmode ? "fast" : "accu",
           r.ms_cblas, r.ms_cpu, r.ms_neon,
           r.gf_cblas, r.gf_cpu, r.gf_neon,
           r.speedup_neon_vs_cblas,
           r.speedup_neon_vs_cpu,
           r.err_cpu, r.err_neon);
}

static void print_csv_header() {
    printf("m,n,k,s,mode,"
           "ms_cblas,ms_cpu,ms_neon,"
           "gf_cblas,gf_cpu,gf_neon,"
           "speedup_neon_vs_cblas,speedup_neon_vs_cpu,"
           "err_cpu,err_neon\n");
}

static void print_csv_row(const Row& r) {
    printf("%zu,%zu,%zu,%u,%s,"
           "%.4f,%.4f,%.4f,"
           "%.2f,%.2f,%.2f,"
           "%.4f,%.4f,"
           "%.4e,%.4e\n",
           r.m, r.n, r.k, r.s,
           r.fastmode ? "fast" : "accu",
           r.ms_cblas, r.ms_cpu, r.ms_neon,
           r.gf_cblas, r.gf_cpu, r.gf_neon,
           r.speedup_neon_vs_cblas, r.speedup_neon_vs_cpu,
           r.err_cpu, r.err_neon);
}

// ═══════════════════════════════════════════════════════════════
int main(int argc, char** argv) {

    // Parse flags
    bool csv_mode    = false;
    bool quick_mode  = false;   // --quick: small sizes only
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--csv")   csv_mode   = true;
        if (a == "--quick") quick_mode = true;
    }

    // ── Benchmark configurations ─────────────────────────────
    //
    // Matrix sizes from paper (square: m=n=k)
    const std::vector<size_t> sizes_full  = {256, 512, 1024, 2048, 4096};
    const std::vector<size_t> sizes_quick = {256, 512, 1024};

    const std::vector<size_t>& sizes = quick_mode ? sizes_quick : sizes_full;

    // s values for "s sweep" (fixed size, vary precision)
    const std::vector<unsigned> s_sweep = {8, 10, 12, 14, 16, 18, 20};

    // s values for "size sweep" (fixed s=14, vary matrix size)
    const unsigned s_fixed = 14;

    // ── Section 1: size sweep at s=14, fastmode=true ─────────
    if (!csv_mode) {
        printf("\n╔══════════════════════════════════════════╗\n");
        printf("║  Section 1: Size sweep  (s=14, fast)    ║\n");
        printf("╚══════════════════════════════════════════╝\n\n");
        print_header_human();
    } else {
        printf("# Section 1: size sweep s=14 fast\n");
        print_csv_header();
    }

    for (size_t sz : sizes) {
        auto r = benchmark_one(sz, sz, sz, s_fixed, true);
        if (csv_mode) print_csv_row(r);
        else          print_row_human(r);
    }

    // ── Section 2: s sweep at m=n=k=1024, fastmode=true ──────
    if (!csv_mode) {
        printf("\n╔══════════════════════════════════════════╗\n");
        printf("║  Section 2: s sweep  (m=n=k=1024, fast) ║\n");
        printf("╚══════════════════════════════════════════╝\n\n");
        print_header_human();
    } else {
        printf("\n# Section 2: s sweep m=n=k=1024 fast\n");
        print_csv_header();
    }

    const size_t sz_fixed = quick_mode ? 512 : 1024;
    for (unsigned s : s_sweep) {
        auto r = benchmark_one(sz_fixed, sz_fixed, sz_fixed, s, true);
        if (csv_mode) print_csv_row(r);
        else          print_row_human(r);
    }

    // ── Section 3: fastmode vs accumode at m=n=k=512 ─────────
    if (!csv_mode) {
        printf("\n╔══════════════════════════════════════════╗\n");
        printf("║  Section 3: fast vs accu  (m=n=k=512)   ║\n");
        printf("╚══════════════════════════════════════════╝\n\n");
        print_header_human();
    } else {
        printf("\n# Section 3: fast vs accu m=n=k=512\n");
        print_csv_header();
    }

    for (unsigned s : {8u, 14u, 20u}) {
        for (bool fast : {true, false}) {
            auto r = benchmark_one(512, 512, 512, s, fast);
            if (csv_mode) print_csv_row(r);
            else          print_row_human(r);
        }
    }

    // ── Section 4: precision table (s sweep, fixed size) ─────
    if (!csv_mode) {
        printf("\n╔══════════════════════════════════════════╗\n");
        printf("║  Section 4: Precision  (m=n=k=256, fast) ║\n");
        printf("╚══════════════════════════════════════════╝\n\n");
        printf("%-4s  %12s  %12s\n", "s", "err_cpu", "err_neon");
        printf("%s\n", std::string(32, '-').c_str());
        for (unsigned s : {4u,6u,8u,10u,12u,14u,16u,18u,20u}) {
            auto r = benchmark_one(256, 256, 256, s, true);
            printf("%-4u  %12.3e  %12.3e\n", s, r.err_cpu, r.err_neon);
        }
    }

    if (!csv_mode) {
        printf("\nDone. Run with --csv for machine-readable output.\n");
        printf("     Run with --quick for faster sweep (smaller sizes).\n");
    }

    return 0;
}