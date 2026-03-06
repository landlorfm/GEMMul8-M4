// tests/test_tile_pipeline.cpp
//
// 验证tile_pipeline的cache布局改变不影响正确性。
// 策略：用简化的stub替代cpu_conv32i和cpu_inverse_scaling，
//       直接验证数值正确性。
//
// 编译：
//   clang++ -std=c++17 -O2 -march=armv8-a+simd \
//       src/neon/neon_int8_gemm.cpp \
//       tests/test_tile_pipeline.cpp \
//       -I include -o test_pipeline && ./test_pipeline

// #include <cstdint>
// #include <cstddef>
// #include <cstdio>
// #include <cstring>
// #include <vector>
// #include <random>
// #include <cmath>
// #include <cassert>

#include "../src/neon/tile_pipeline.hpp"
// ── Inline stubs for CPU Part3 and Part4 ────────────────────
// These replicate the essential logic without needing the full
// project build system.
namespace oz2 { namespace cpu {

// Part3 stub: mod p where p is a small prime
// For testing we use p=127 for mod_idx>0, cast for mod_idx=0
void conv32i_2_8i_cpu(
    size_t mod_idx, size_t sizeC,
    const int32_t* C32i, int8_t* C8i
) {
    if (mod_idx == 0) {
        for (size_t i = 0; i < sizeC; ++i)
            C8i[i] = static_cast<int8_t>(C32i[i]);
        return;
    }
    // Use a fixed small prime for testing
    const int32_t p = 127;
    for (size_t i = 0; i < sizeC; ++i) {
        int32_t r = C32i[i] % p;
        if (r < 0) r += p;
        if (r > 63) r -= p;
        C8i[i] = static_cast<int8_t>(r);
    }
}

// Part4 stub: simplified CRT (identity for single modulus test)
// For a 2-modulus case with p0=256, p1=127:
//   The real CRT is complex; here we just verify that the
//   C8i_local layout (incC8i = Mc*Nc) is read correctly.
//
// We use a verifiable formula:
//   output[row][col] = sum over mod of C8i[mod][row][col]
//   (not real CRT, but tests that all moduli are accessed)
void inverse_scaling_fp64(
    bool            /*P_is_double*/,
    unsigned        num_moduli,
    size_t          m,
    size_t          n,
    const int8_t*   C8i,
    size_t          ldc8i,
    size_t          incC8i,
    double*         C,
    size_t          ldc,
    const int16_t*  /*sftA*/,
    const int16_t*  /*sftB*/,
    double          alpha,
    double          beta
) {
    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
            double acc = 0.0;
            for (unsigned mod = 0; mod < num_moduli; ++mod) {
                // Access pattern: C8i[mod*incC8i + row*ldc8i + col]
                acc += static_cast<double>(
                    C8i[mod * incC8i + row * ldc8i + col]
                );
            }
            C[row * ldc + col] = alpha * acc + beta * C[row * ldc + col];
        }
    }
}

}} // namespace oz2::cpu

// ── Now include tile_pipeline (after stubs are defined) ──────
#include "../src/neon/tile_pipeline.hpp"
#include "../src/neon/neon_int8_gemm.hpp"

// tile_pipeline.cpp inlined here to avoid separate compilation
// (stubs must be visible at link time)
#include "../src/neon/tile_pipeline.cpp"

#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <cmath>
#include <cassert>

// ── Reference: compute expected result using same stubs ──────
static void ref_tile_pipeline(
    unsigned num_moduli,
    size_t Mc, size_t Nc, size_t Kc,
    const int8_t* const* A8i, size_t lda8i,
    const int8_t* const* B8i, size_t ldb8i,
    double* C, size_t ldc,
    const int16_t* sftA, const int16_t* sftB,
    double alpha, double beta
) {
    const size_t tile_size = Mc * Nc;

    // C8i stored with OLD layout: incC8i = m*n (= tile_size here)
    // but accessed identically since Mc=m, Nc=n for single tile
    std::vector<int8_t>  C8i_ref(num_moduli * tile_size, 0);
    std::vector<int32_t> C32i(tile_size);

    for (unsigned mod = 0; mod < num_moduli; ++mod) {
        // Part2: scalar reference GEMM
        for (size_t r = 0; r < Mc; ++r)
            for (size_t c = 0; c < Nc; ++c) {
                int32_t acc = 0;
                for (size_t t = 0; t < Kc; ++t)
                    acc += (int32_t)A8i[mod][r*lda8i+t] *
                           (int32_t)B8i[mod][c*ldb8i+t];
                C32i[r*Nc+c] = acc;
            }

        // Part3: same stub
        oz2::cpu::conv32i_2_8i_cpu(
            mod, tile_size, C32i.data(),
            C8i_ref.data() + mod * tile_size);
    }

    // Part4: same stub, incC8i = tile_size
    oz2::cpu::inverse_scaling_fp64(
        true, num_moduli, Mc, Nc,
        C8i_ref.data(), Nc, tile_size,
        C, ldc, sftA, sftB, alpha, beta);
}

// ── Test runner ──────────────────────────────────────────────
static bool run_test(const char* name,
                     unsigned s, size_t Mc, size_t Nc, size_t Kc,
                     unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist8(-64, 63);

    // Build A8i and B8i for each modulus
    std::vector<std::vector<int8_t>> A_data(s), B_data(s);
    std::vector<const int8_t*> A8i(s), B8i(s);
    for (unsigned mod = 0; mod < s; ++mod) {
        A_data[mod].resize(Mc * Kc);
        B_data[mod].resize(Nc * Kc);
        for (auto& v : A_data[mod]) v = (int8_t)dist8(rng);
        for (auto& v : B_data[mod]) v = (int8_t)dist8(rng);
        A8i[mod] = A_data[mod].data();
        B8i[mod] = B_data[mod].data();
    }

    // sft arrays (use small values to avoid scalbn issues in stub)
    std::vector<int16_t> sftA(Mc, 0), sftB(Nc, 0);

    // Reference result
    std::vector<double> C_ref(Mc * Nc, 0.0);
    ref_tile_pipeline(s, Mc, Nc, Kc,
                      A8i.data(), Kc, B8i.data(), Kc,
                      C_ref.data(), Nc,
                      sftA.data(), sftB.data(), 1.0, 0.0);

    // Tested result
    std::vector<double> C_test(Mc * Nc, 0.0);
    oz2::neon::tile_pipeline(
        s, true, Mc, Nc, Kc,
        A8i.data(), Kc, B8i.data(), Kc,
        C_test.data(), Nc,
        sftA.data(), sftB.data(), 1.0, 0.0);

    // Compare (should be bit-exact: same integer ops + same stubs)
    int mismatches = 0;
    for (size_t i = 0; i < Mc * Nc; ++i) {
        if (C_ref[i] != C_test[i]) {
            if (mismatches < 3)
                printf("  MISMATCH [%zu]: ref=%.1f test=%.1f\n",
                       i, C_ref[i], C_test[i]);
            ++mismatches;
        }
    }

    bool pass = (mismatches == 0);
    printf("[%s] s=%-2u Mc=%-4zu Nc=%-4zu Kc=%-4zu  %s\n",
           name, s, Mc, Nc, Kc, pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    printf("=== tile_pipeline correctness tests ===\n\n");

    int total = 0, passed = 0;
    auto T = [&](const char* n, unsigned s,
                 size_t Mc, size_t Nc, size_t Kc, unsigned seed=42){
        ++total; passed += run_test(n, s, Mc, Nc, Kc, seed);
    };

    // ── Basic functionality ──
    T("s2_16x16x16",    2,  16,  16,  16);
    T("s4_16x16x16",    4,  16,  16,  16);
    T("s8_16x16x16",    8,  16,  16,  16);

    // ── Typical config (s=14, Mc=Nc=64, Kc=512) ──
    T("s14_64x64x512", 14,  64,  64, 512);

    // ── Max moduli ──
    T("s20_64x64x512", 20,  64,  64, 512);

    // ── Non-square tiles ──
    T("s8_32x64x256",   8,  32,  64, 256);
    T("s8_64x32x256",   8,  64,  32, 256);

    // ── k tail (Kc not multiple of 16) ──
    T("s4_16x16x17",    4,  16,  16,  17);
    T("s4_16x16x33",    4,  16,  16,  33);

    // ── alpha/beta test ──
    {
        ++total;
        unsigned s = 4; size_t Mc=16, Nc=16, Kc=16;
        std::vector<std::vector<int8_t>> Ad(s), Bd(s);
        std::vector<const int8_t*> A8i(s), B8i(s);
        for (unsigned m=0; m<s; ++m) {
            Ad[m].assign(Mc*Kc, 1); Bd[m].assign(Nc*Kc, 1);
            A8i[m]=Ad[m].data(); B8i[m]=Bd[m].data();
        }
        std::vector<int16_t> sA(Mc,0), sB(Nc,0);
        std::vector<double> C_init(Mc*Nc, 10.0);
        std::vector<double> C_test = C_init;
        std::vector<double> C_ref  = C_init;

        oz2::neon::tile_pipeline(s,true,Mc,Nc,Kc,
            A8i.data(),Kc,B8i.data(),Kc,
            C_test.data(),Nc,sA.data(),sB.data(),2.0,3.0);
        ref_tile_pipeline(s,Mc,Nc,Kc,
            A8i.data(),Kc,B8i.data(),Kc,
            C_ref.data(),Nc,sA.data(),sB.data(),2.0,3.0);

        bool ok = true;
        for (size_t i=0; i<Mc*Nc; ++i)
            if (C_ref[i] != C_test[i]) { ok=false; break; }
        printf("[alpha_beta] alpha=2 beta=3  %s\n", ok?"PASS":"FAIL");
        passed += ok;
    }

    printf("\n=== Results: %d/%d passed ===\n", passed, total);
    return (passed == total) ? 0 : 1;
}