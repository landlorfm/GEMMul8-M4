// tests/test_neon_int8_gemm.cpp
//
// 编译：
//   clang++ -std=c++17 -O2 -march=armv8-a+simd \
//       src/neon/neon_int8_gemm.cpp \
//       tests/test_neon_int8_gemm.cpp \
//       -I include -o test_neon && ./test_neon

#include "../src/neon/neon_int8_gemm.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <chrono>

// ── Scalar reference (independent, no project deps) ────────
static void ref_gemm(
    size_t m, size_t n, size_t k,
    const int8_t* A, size_t lda,
    const int8_t* B, size_t ldb,
    int32_t* C, size_t ldc
) {
    for (size_t r = 0; r < m; ++r)
        for (size_t c = 0; c < n; ++c) {
            int32_t acc = 0;
            for (size_t t = 0; t < k; ++t)
                acc += (int32_t)A[r*lda+t] * (int32_t)B[c*ldb+t];
            C[r*ldc+c] = acc;
        }
}

// ── Test runner ─────────────────────────────────────────────
static bool run_test(const char* name,
                     size_t m, size_t n, size_t k,
                     unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-64, 63);

    std::vector<int8_t>  A(m*k), B(n*k);
    std::vector<int32_t> C_ref(m*n), C_neon(m*n);

    for (auto& v : A) v = (int8_t)dist(rng);
    for (auto& v : B) v = (int8_t)dist(rng);

    ref_gemm(m, n, k, A.data(), k, B.data(), k, C_ref.data(),  n);
    oz2::neon::gemm_int8(m, n, k,
                         A.data(), k,
                         B.data(), k,
                         C_neon.data(), n);

    int mismatches = 0;
    for (size_t i = 0; i < m*n; ++i) {
        if (C_ref[i] != C_neon[i]) {
            if (mismatches < 3)
                printf("  MISMATCH [%zu]: ref=%d neon=%d\n",
                       i, C_ref[i], C_neon[i]);
            ++mismatches;
        }
    }

    bool pass = (mismatches == 0);
    printf("[%s] m=%-5zu n=%-5zu k=%-5zu  %s\n",
           name, m, n, k, pass ? "PASS" : "FAIL");
    return pass;
}

// ── Performance measurement ─────────────────────────────────
static void bench(size_t m, size_t n, size_t k, int iters = 5) {
    std::vector<int8_t>  A(m*k, 1), B(n*k, 1);
    std::vector<int32_t> C(m*n);

    // Warmup
    oz2::neon::gemm_int8(m, n, k, A.data(), k, B.data(), k, C.data(), n);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i)
        oz2::neon::gemm_int8(m, n, k, A.data(), k, B.data(), k, C.data(), n);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1-t0).count() / iters;
    // effective ops = 2*m*n*k (multiply + accumulate)
    double gops = 2.0 * m * n * k / (ms * 1e-3) / 1e9;
    printf("  bench m=%zu n=%zu k=%zu: %.2f ms  %.1f GOPS\n",
           m, n, k, ms, gops);
}

int main() {
    printf("=== neon_int8_gemm correctness tests ===\n");
    printf("NEON available: %s\n\n", oz2::neon::neon_available() ? "YES" : "NO");

    int total = 0, passed = 0;

    // ── Correctness: edge cases ──
    auto T = [&](const char* n, size_t m, size_t nc, size_t k, unsigned s=42){
        ++total; passed += run_test(n, m, nc, k, s);
    };

    // Minimal
    T("1x1x1",       1,   1,   1);
    T("1x1x16",      1,   1,  16);

    // MR boundary (MR=4)
    T("4x4x16",      4,   4,  16);
    T("3x4x16",      3,   4,  16);   // m not multiple of MR
    T("5x4x16",      5,   4,  16);   // m = MR+1

    // k boundary
    T("16x16x1",    16,  16,   1);   // k=1
    T("16x16x15",   16,  16,  15);   // k not multiple of 16
    T("16x16x16",   16,  16,  16);   // k exact multiple
    T("16x16x17",   16,  16,  17);   // k=16+1

    // Non-square
    T("32x16x64",   32,  16,  64);
    T("16x32x64",   16,  32,  64);
    T("64x32x128",  64,  32, 128);

    // Typical tile sizes from sme_config
    T("64x64x512",  64,  64, 512);

    // Max value overflow safety check
    // max accumulator = 127 * 127 * k
    // k=512: 127*127*512 = 8,257,536 << INT32_MAX ✓
    {
        size_t m=64, n=64, k=512;
        std::vector<int8_t>  A(m*k, 127), B(n*k, 127);
        std::vector<int32_t> Cr(m*n), Cn(m*n);
        ref_gemm(m,n,k,A.data(),k,B.data(),k,Cr.data(),n);
        oz2::neon::gemm_int8(m,n,k,A.data(),k,B.data(),k,Cn.data(),n);
        bool ok = (memcmp(Cr.data(),Cn.data(),m*n*4)==0);
        printf("[max_val_64x64x512] expected=%d  %s\n",
               127*127*(int)k, ok ? "PASS" : "FAIL");
        ++total; passed += ok;
    }

    // Large matrix correctness
    T("256x256x256", 256, 256, 256);

    printf("\n=== Results: %d/%d passed ===\n\n", passed, total);

    // ── Performance ──
    if (passed == total) {
        printf("=== Performance (NEON INT8) ===\n");
        bench(64,   64,  512);
        bench(256,  256, 512);
        bench(1024, 1024, 512);
    }

    return (passed == total) ? 0 : 1;
}