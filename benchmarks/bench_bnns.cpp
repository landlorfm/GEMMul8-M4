// bench_bnns.cpp
//
// BNNS feasibility validation for OS II Part 2
//
// Tests three questions:
//   Q1. Does BNNS produce bit-exact int8*int8->int32 results?
//   Q2. Which BNNS API path is available and working?
//   Q3. How does BNNS performance compare to the current triple-loop?
//
// Compile (on macOS):
//   clang++ -std=c++17 -O3 -march=armv8-a+simd \
//       bench_bnns.cpp \
//       -framework Accelerate \
//       -o bench_bnns
//
// Run:
//   ./bench_bnns            # correctness + perf
//   ./bench_bnns --verify   # correctness only, verbose
//   ./bench_bnns --perf     # perf only

#include <Accelerate/Accelerate.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <string>
#include <cassert>

// ── Timing ───────────────────────────────────────────────────
template<typename Fn>
static double median_ms(Fn&& fn, int warmup = 3, int reps = 9) {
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

// ── Reference: scalar int8*int8->int32 ───────────────────────
// Layout: C[m*n] = A[m*k] * B[n*k]^T  (B stored as n*k, OS II convention)
static void ref_gemm(size_t m, size_t n, size_t k,
    const int8_t* A, const int8_t* B, int32_t* C)
{
    for (size_t r = 0; r < m; ++r)
        for (size_t c = 0; c < n; ++c) {
            int32_t acc = 0;
            for (size_t t = 0; t < k; ++t)
                acc += (int32_t)A[r*k+t] * (int32_t)B[c*k+t];
            C[r*n+c] = acc;
        }
}

// ── Auto-vec baseline (current neon_part2_gemm.cpp) ───────────
static void autovec_gemm(size_t m, size_t n, size_t k,
    const int8_t* A, const int8_t* B, int32_t* C)
{
    for (size_t r = 0; r < m; ++r) {
        const int8_t* Ar = A + r*k;
        int32_t*      Cr = C + r*n;
        for (size_t c = 0; c < n; ++c) {
            const int8_t* Br = B + c*k;
            int32_t acc = 0;
            #pragma clang loop vectorize(enable) interleave(enable)
            for (size_t t = 0; t < k; ++t)
                acc += (int32_t)Ar[t] * (int32_t)Br[t];
            Cr[c] = acc;
        }
    }
}

// ── FP32 sgemm path ───────────────────────────────────────────
static void sgemm_path(size_t m, size_t n, size_t k,
    const int8_t* A, const int8_t* B, int32_t* C,
    float* Af, float* Bf, float* Cf)
{
    for (size_t i = 0; i < m*k; ++i) Af[i] = (float)A[i];
    for (size_t i = 0; i < n*k; ++i) Bf[i] = (float)B[i];
    // C = A * B^T: B is n*k stored row-major, so pass as-is with TransB
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
        (int)m, (int)n, (int)k, 1.0f,
        Af, (int)k, Bf, (int)k, 0.0f, Cf, (int)n);
    for (size_t i = 0; i < m*n; ++i)
        C[i] = (int32_t)std::lroundf(Cf[i]);
}

// ── Correctness check ─────────────────────────────────────────
static bool check(const char* tag, size_t sz,
    const int32_t* ref, const int32_t* got)
{
    int bad = 0; int32_t maxd = 0;
    for (size_t i = 0; i < sz; ++i) {
        int32_t d = std::abs(ref[i] - got[i]);
        maxd = std::max(maxd, d);
        if (d) ++bad;
    }
    bool ok = (bad == 0);
    printf("    [%-18s] %s  mismatches=%d  max_diff=%d\n",
           tag, ok ? "PASS" : "FAIL", bad, maxd);
    return ok;
}

int main(int argc, char** argv) {
    bool do_verify = true, do_perf = true, verbose = false;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--verify") { do_perf = false; verbose = true; }
        if (a == "--perf")   { do_verify = false; }
        if (a == "-v")       { verbose = true; }
    }

    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║  BNNS feasibility: int8*int8->int32 for OS II Part 2      ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n\n");

    // ═════════════════════════════════════════════════════════════
    // SECTION 1: Correctness
    // ═════════════════════════════════════════════════════════════
    if (do_verify) {
        printf("── Correctness Tests ───────────────────────────────────────\n\n");

        std::mt19937 rng(42);
        std::uniform_int_distribution<int> dist(-127, 127);

        struct TC { size_t m, n, k; const char* label; };
        TC cases[] = {
            {4,   4,   4,    "4x4x4 (tiny)"},
            {64,  64,  64,   "64x64x64"},
            {64,  64,  512,  "64x64x512 (OS-II tile Kc=512)"},
            {1024,1024,1024, "1024x1024x1024 (OS-II full)"},
            
        };

        for (auto& tc : cases) {
            size_t m=tc.m, n=tc.n, k=tc.k;
            printf("  Test: %s\n", tc.label);

            // Overflow check for FP32 path
            int64_t max_acc = (int64_t)127*127*(int64_t)k;
            bool fp32_safe = max_acc <= (1LL<<24);
            printf("    max_acc=%lld  fp32_exact=%s\n",
                   (long long)max_acc, fp32_safe ? "yes" : "NO");

            std::vector<int8_t>  A(m*k), B(n*k);
            std::vector<int32_t> C_ref(m*n), C_out(m*n);
            std::vector<float>   Af(m*k), Bf(n*k), Cf(m*n);
            for (auto& x : A) x = (int8_t)dist(rng);
            for (auto& x : B) x = (int8_t)dist(rng);

            ref_gemm(m, n, k, A.data(), B.data(), C_ref.data());

            // autovec
            std::fill(C_out.begin(), C_out.end(), 0);
            autovec_gemm(m, n, k, A.data(), B.data(), C_out.data());
            check("autovec", m*n, C_ref.data(), C_out.data());

            // sgemm FP32
            std::fill(C_out.begin(), C_out.end(), 0);
            sgemm_path(m, n, k, A.data(), B.data(), C_out.data(),
                       Af.data(), Bf.data(), Cf.data());
            check("sgemm_fp32", m*n, C_ref.data(), C_out.data());

            // BNNS FullyConnected — row-by-row
            {
                BNNSLayerParametersFullyConnected p = {};
                p.i_desc.layout = BNNSDataLayoutVector;
                p.i_desc.size[0] = k;
                p.i_desc.data_type = BNNSDataTypeInt8;
                p.i_desc.data_scale = 1.0f; p.i_desc.data_bias = 0.0f;
                p.o_desc.layout = BNNSDataLayoutVector;
                p.o_desc.size[0] = n;
                p.o_desc.data_type = BNNSDataTypeInt32;
                p.o_desc.data_scale = 1.0f; p.o_desc.data_bias = 0.0f;
                p.w_desc.layout = BNNSDataLayoutRowMajorMatrix;
                p.w_desc.size[0] = k; p.w_desc.size[1] = n;
                p.w_desc.data_type = BNNSDataTypeInt8;
                p.w_desc.data_scale = 1.0f; p.w_desc.data_bias = 0.0f;
                p.w_desc.data = (void*)B.data();
                p.bias.data = nullptr;

                BNNSFilter filt = BNNSFilterCreateLayerFullyConnected(&p, nullptr);
                if (!filt) {
                    printf("    [%-18s] UNAVAILABLE (filter creation failed)\n",
                           "bnns_fc_row");
                } else {
                    std::fill(C_out.begin(), C_out.end(), 0);
                    bool ok = true;
                    for (size_t r = 0; r < m && ok; ++r)
                        ok = (BNNSFilterApply(filt,
                            A.data()+r*k, C_out.data()+r*n) == 0);
                    if (!ok)
                        printf("    [%-18s] BNNSFilterApply returned error\n",
                               "bnns_fc_row");
                    else
                        check("bnns_fc_row", m*n, C_ref.data(), C_out.data());
                    BNNSFilterDestroy(filt);
                }
            }

            // BNNS FullyConnected — batch (m rows at once)
            {
                BNNSLayerParametersFullyConnected p = {};
                p.i_desc.layout = BNNSDataLayoutVector;
                p.i_desc.size[0] = k;
                p.i_desc.data_type = BNNSDataTypeInt8;
                p.i_desc.data_scale = 1.0f; p.i_desc.data_bias = 0.0f;
                p.o_desc.layout = BNNSDataLayoutVector;
                p.o_desc.size[0] = n;
                p.o_desc.data_type = BNNSDataTypeInt32;
                p.o_desc.data_scale = 1.0f; p.o_desc.data_bias = 0.0f;
                p.w_desc.layout = BNNSDataLayoutRowMajorMatrix;
                p.w_desc.size[0] = k; p.w_desc.size[1] = n;
                p.w_desc.data_type = BNNSDataTypeInt8;
                p.w_desc.data_scale = 1.0f; p.w_desc.data_bias = 0.0f;
                p.w_desc.data = (void*)B.data();
                p.bias.data = nullptr;

                BNNSFilter filt = BNNSFilterCreateLayerFullyConnected(&p, nullptr);
                if (!filt) {
                    printf("    [%-18s] UNAVAILABLE\n", "bnns_fc_batch");
                } else {
                    std::fill(C_out.begin(), C_out.end(), 0);
                    int ret = BNNSFilterApplyBatch(filt, m,
                        A.data(), k, C_out.data(), n);
                    if (ret != 0)
                        printf("    [%-18s] BNNSFilterApplyBatch error=%d\n",
                               "bnns_fc_batch", ret);
                    else
                        check("bnns_fc_batch", m*n, C_ref.data(), C_out.data());
                    BNNSFilterDestroy(filt);
                }
            }

            printf("\n");
        }
    }

    // ═════════════════════════════════════════════════════════════
    // SECTION 2: Performance
    // ═════════════════════════════════════════════════════════════
    if (do_perf) {
        printf("── Performance: N=1024, s=14 ───────────────────────────────\n\n");

        const size_t N = 1024, m = N, n = N, k = N;
        const unsigned s = 14;
        const double ops1 = 2.0 * m * n * k;
        auto gops = [&](double ms){ return ops1/(ms*1e-3)/1e9; };

        std::mt19937 rng(77);
        std::uniform_int_distribution<int> dist(-127, 127);

        // Per-modulus buffers (s copies, like real OS II)
        std::vector<std::vector<int8_t>>  As(s, std::vector<int8_t>(m*k));
        std::vector<std::vector<int8_t>>  Bs(s, std::vector<int8_t>(n*k));
        std::vector<std::vector<int32_t>> Cs(s, std::vector<int32_t>(m*n,0));
        for (unsigned i = 0; i < s; ++i) {
            for (auto& x : As[i]) x = (int8_t)dist(rng);
            for (auto& x : Bs[i]) x = (int8_t)dist(rng);
        }
        std::vector<float> Af(m*k), Bf(n*k), Cf(m*n);

        printf("  Single-GEMM timings (one modulus, N=1024):\n");
        printf("  %-22s  %8s  %7s  %8s\n", "method", "ms", "GOPS", "speedup");
        printf("  %s\n", std::string(52,'-').c_str());

        // Autovec (baseline)
        double t_av = median_ms([&]{
            autovec_gemm(m, n, k, As[0].data(), Bs[0].data(), Cs[0].data());
        });
        printf("  %-22s  %8.2f  %7.1f  %8s\n",
               "autovec (baseline)", t_av, gops(t_av), "1.00x");

        // sgemm FP32 (total: conv+sgemm+round)
        double t_conv = median_ms([&]{
            for (size_t i=0;i<m*k;++i) Af[i]=(float)As[0][i];
            for (size_t i=0;i<n*k;++i) Bf[i]=(float)Bs[0][i];
        });
        double t_sg = median_ms([&]{
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)m,(int)n,(int)k,1.0f,
                Af.data(),(int)k, Bf.data(),(int)k,
                0.0f, Cf.data(),(int)n);
        });
        double t_rnd = median_ms([&]{
            for (size_t i=0;i<m*n;++i) Cs[0][i]=(int32_t)std::lroundf(Cf[i]);
        });
        double t_sg_tot = t_conv + t_sg + t_rnd;
        printf("  %-22s  %8.2f  %7.1f  %7.2fx\n",
               "sgemm_fp32", t_sg_tot, gops(t_sg_tot), t_av/t_sg_tot);
        printf("    conv=%.2f  sgemm=%.2f  round=%.2f ms\n",
               t_conv, t_sg, t_rnd);

        // BNNS row-by-row
        {
            BNNSLayerParametersFullyConnected p = {};
            p.i_desc.layout=BNNSDataLayoutVector; p.i_desc.size[0]=k;
            p.i_desc.data_type=BNNSDataTypeInt8;
            p.i_desc.data_scale=1.f; p.i_desc.data_bias=0.f;
            p.o_desc.layout=BNNSDataLayoutVector; p.o_desc.size[0]=n;
            p.o_desc.data_type=BNNSDataTypeInt32;
            p.o_desc.data_scale=1.f; p.o_desc.data_bias=0.f;
            p.w_desc.layout=BNNSDataLayoutRowMajorMatrix;
            p.w_desc.size[0]=k; p.w_desc.size[1]=n;
            p.w_desc.data_type=BNNSDataTypeInt8;
            p.w_desc.data_scale=1.f; p.w_desc.data_bias=0.f;
            p.w_desc.data=(void*)Bs[0].data();
            p.bias.data=nullptr;
            BNNSFilter f = BNNSFilterCreateLayerFullyConnected(&p, nullptr);
            if (f) {
                double t = median_ms([&]{
                    for (size_t r=0;r<m;++r)
                        BNNSFilterApply(f, As[0].data()+r*k, Cs[0].data()+r*n);
                });
                printf("  %-22s  %8.2f  %7.1f  %7.2fx\n",
                       "bnns_fc_row", t, gops(t), t_av/t);
                BNNSFilterDestroy(f);
            } else {
                printf("  %-22s  UNAVAILABLE\n", "bnns_fc_row");
            }
        }

        // BNNS batch
        {
            BNNSLayerParametersFullyConnected p = {};
            p.i_desc.layout=BNNSDataLayoutVector; p.i_desc.size[0]=k;
            p.i_desc.data_type=BNNSDataTypeInt8;
            p.i_desc.data_scale=1.f; p.i_desc.data_bias=0.f;
            p.o_desc.layout=BNNSDataLayoutVector; p.o_desc.size[0]=n;
            p.o_desc.data_type=BNNSDataTypeInt32;
            p.o_desc.data_scale=1.f; p.o_desc.data_bias=0.f;
            p.w_desc.layout=BNNSDataLayoutRowMajorMatrix;
            p.w_desc.size[0]=k; p.w_desc.size[1]=n;
            p.w_desc.data_type=BNNSDataTypeInt8;
            p.w_desc.data_scale=1.f; p.w_desc.data_bias=0.f;
            p.w_desc.data=(void*)Bs[0].data();
            p.bias.data=nullptr;
            BNNSFilter f = BNNSFilterCreateLayerFullyConnected(&p, nullptr);
            if (f) {
                double t = median_ms([&]{
                    BNNSFilterApplyBatch(f, m,
                        As[0].data(), k, Cs[0].data(), n);
                });
                printf("  %-22s  %8.2f  %7.1f  %7.2fx\n",
                       "bnns_fc_batch", t, gops(t), t_av/t);
                BNNSFilterDestroy(f);
            } else {
                printf("  %-22s  UNAVAILABLE\n", "bnns_fc_batch");
            }
        }

        printf("\n  Full s=%u moduli (total Part 2):\n", s);
        printf("  %-22s  %8s  %s\n", "method", "total_ms", "vs_autovec");
        printf("  %s\n", std::string(45,'-').c_str());

        // autovec s moduli
        double t_av_s = median_ms([&]{
            for (unsigned i=0;i<s;++i)
                autovec_gemm(m,n,k, As[i].data(), Bs[i].data(), Cs[i].data());
        });
        printf("  %-22s  %8.1f ms  1.00x\n", "autovec x14", t_av_s);

        // sgemm s moduli
        double t_sg_s = median_ms([&]{
            for (unsigned i=0;i<s;++i) {
                for (size_t j=0;j<m*k;++j) Af[j]=(float)As[i][j];
                for (size_t j=0;j<n*k;++j) Bf[j]=(float)Bs[i][j];
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)m,(int)n,(int)k,1.0f,
                    Af.data(),(int)k, Bf.data(),(int)k,
                    0.0f, Cf.data(),(int)n);
                for (size_t j=0;j<m*n;++j)
                    Cs[i][j]=(int32_t)std::lroundf(Cf[j]);
            }
        });
        printf("  %-22s  %8.1f ms  %.2fx\n",
               "sgemm_fp32 x14", t_sg_s, t_av_s/t_sg_s);

        // BNNS batch s moduli
        {
            std::vector<BNNSFilter> filters(s, nullptr);
            bool all_ok = true;
            for (unsigned i=0;i<s;++i) {
                BNNSLayerParametersFullyConnected p = {};
                p.i_desc.layout=BNNSDataLayoutVector; p.i_desc.size[0]=k;
                p.i_desc.data_type=BNNSDataTypeInt8;
                p.i_desc.data_scale=1.f; p.i_desc.data_bias=0.f;
                p.o_desc.layout=BNNSDataLayoutVector; p.o_desc.size[0]=n;
                p.o_desc.data_type=BNNSDataTypeInt32;
                p.o_desc.data_scale=1.f; p.o_desc.data_bias=0.f;
                p.w_desc.layout=BNNSDataLayoutRowMajorMatrix;
                p.w_desc.size[0]=k; p.w_desc.size[1]=n;
                p.w_desc.data_type=BNNSDataTypeInt8;
                p.w_desc.data_scale=1.f; p.w_desc.data_bias=0.f;
                p.w_desc.data=(void*)Bs[i].data();
                p.bias.data=nullptr;
                filters[i]=BNNSFilterCreateLayerFullyConnected(&p, nullptr);
                if (!filters[i]) { all_ok=false; break; }
            }
            if (all_ok) {
                double t = median_ms([&]{
                    for (unsigned i=0;i<s;++i)
                        BNNSFilterApplyBatch(filters[i], m,
                            As[i].data(), k, Cs[i].data(), n);
                });
                printf("  %-22s  %8.1f ms  %.2fx\n",
                       "bnns_fc_batch x14", t, t_av_s/t);
            } else {
                printf("  %-22s  UNAVAILABLE\n", "bnns_fc_batch x14");
            }
            for (auto f : filters) if (f) BNNSFilterDestroy(f);
        }

        printf("\n");
        printf("  Predicted end-to-end N=1024 s=14 (Part1+Part2+Part3+4):\n");
        double p1 = 74.7;
        double p34 = 10.0;
        printf("  %-22s  Part1=%.1f + Part2=%.1f + rest=%.1f = %.1f ms\n",
               "current (autovec)", p1, t_av_s, p34, p1+t_av_s+p34);
        printf("  %-22s  Part1=%.1f + Part2=%.1f + rest=%.1f = %.1f ms\n",
               "with sgemm_fp32", p1, t_sg_s, p34, p1+t_sg_s+p34);
    }

    printf("── Decision guide ──────────────────────────────────────────\n\n");
    printf("  Use BNNS if:   bnns_fc_batch PASS + speedup > 1.5x autovec\n");
    printf("  Use sgemm_fp32 if: BNNS unavailable/wrong, k<=1024 (always exact)\n");
    printf("  Use autovec if:  sgemm_fp32 speedup < 1.3x (overhead dominates)\n\n");
    return 0;
}