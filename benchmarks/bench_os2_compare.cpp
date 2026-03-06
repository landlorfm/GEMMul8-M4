// =============================================================================
// bench_os2_compare.cpp — OS II 三版本对比 Benchmark
// =============================================================================
//
// 对比：
//   1. 原始 CPU（三重 for 循环 Part2）
//   2. cblas_dgemm（Accelerate AMX，参考基准）
//   3. SME 集成版（Part2 用 sme_int8_gemm_v2）
//
// 编译：
//   clang++ -std=c++17 -O3 -march=armv9-a+sme \
//       bench_os2_compare.cpp ../src/sme/sme_kernel.s \
//       -framework Accelerate -I../common -I. \
//       -o bench_os2_compare
//
// =============================================================================

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cassert>
#include <chrono>
#include <vector>
#include <random>
#include <cmath>
#include <numeric>

#ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
#else
    #include <cblas.h>
#endif

#include "../src/sme/sme_gemm_os2.hpp"

// ── 获取 SVL ────────────────────────────────────────────────────
static inline int get_svl_bytes() {
    int svl = 0;
    // 读取向量长度，乘以 1 倍
    __asm__ volatile("rdsvl %0, #1" : "=r"(svl));
    return svl;
}
using Clock = std::chrono::high_resolution_clock;
using Ms = std::chrono::duration<double, std::milli>;

// =============================================================================
// 独立的 Part2 benchmark（隔离测量，不含 Part1/3/4 开销）
// =============================================================================

// ── 原始 CPU Part2 ──────────────────────────────────────────────
static void part2_cpu_original(
    size_t m, size_t n, size_t k, size_t num_moduli,
    const std::vector<int8_t>& A8i,  // [num_moduli][m × k]
    const std::vector<int8_t>& B8i,  // [num_moduli][n × k]
    std::vector<int32_t>& C32i       // [m × n] 复用缓冲
) {
    const size_t sizeA8i = m * k;
    const size_t sizeB8i = n * k;

    for (size_t i = 0; i < num_moduli; ++i) {
        const int8_t* Ai = A8i.data() + i * sizeA8i;
        const int8_t* Bi = B8i.data() + i * sizeB8i;

        std::fill(C32i.begin(), C32i.end(), int32_t(0));

        for (size_t row = 0; row < m; ++row) {
            const int8_t* A_row = Ai + row * k;
            int32_t*      C_row = C32i.data() + row * n;
            for (size_t col = 0; col < n; ++col) {
                const int8_t* B_row = Bi + col * k;
                int32_t acc = 0;
                #pragma clang loop vectorize(enable)
                for (size_t t = 0; t < k; ++t)
                    acc += (int32_t)A_row[t] * (int32_t)B_row[t];
                C_row[col] = acc;
            }
        }
    }
}

// ── SME Part2 ───────────────────────────────────────────────────
static void part2_sme(
    size_t m, size_t n, size_t k, size_t num_moduli,
    const std::vector<int8_t>& A8i,
    const std::vector<int8_t>& B8i,
    std::vector<int32_t>& C32i,
    std::vector<int8_t>& pack_A_buf,
    std::vector<int8_t>& pack_B_buf
) {
    const size_t sizeA8i = m * k;
    const size_t sizeB8i = n * k;

    for (size_t i = 0; i < num_moduli; ++i) {
        const int8_t* Ai = A8i.data() + i * sizeA8i;
        const int8_t* Bi = B8i.data() + i * sizeB8i;

        std::fill(C32i.begin(), C32i.end(), int32_t(0));

        oz2::cpu::sme::gemm_int8_os2(
            m, n, k, Ai, Bi, C32i.data(),
            pack_A_buf.data(), pack_B_buf.data()
        );
    }
}

// ── cblas_sgemm（FP32 参考，Accelerate AMX）────────────────────
static void part2_cblas_fp32(
    size_t m, size_t n, size_t k, size_t num_moduli,
    const std::vector<float>& Afp,   // [num_moduli][m × k]
    const std::vector<float>& Bfp,   // [num_moduli][n × k]
    std::vector<float>& Cfp          // [m × n]
) {
    const size_t sizeA = m * k;
    const size_t sizeB = n * k;

    for (size_t i = 0; i < num_moduli; ++i) {
        const float* Ai = Afp.data() + i * sizeA;
        const float* Bi = Bfp.data() + i * sizeB;

        // C = A × B^T: m×k × k×n（B 转置）
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,   // A: m×k
            CblasTrans,     // B: n×k → 当做 k×n 的转置
            (int)m, (int)n, (int)k,
            1.0f,
            Ai, (int)k,
            Bi, (int)k,     // ldb = k（B 是 n×k，转置后为 k×n）
            0.0f,
            Cfp.data(), (int)n
        );
    }
}

// =============================================================================
// 正确性验证（SME vs 标量）
// =============================================================================
static bool verify_correctness(size_t m, size_t n, size_t k, size_t num_moduli) {
    const size_t sizeA = m * k;
    const size_t sizeB = n * k;
    const size_t sizeC = m * n;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-5, 5);

    std::vector<int8_t> A8i(num_moduli * sizeA);
    std::vector<int8_t> B8i(num_moduli * sizeB);
    for (auto& v : A8i) v = (int8_t)dist(rng);
    for (auto& v : B8i) v = (int8_t)dist(rng);

    std::vector<int32_t> C_ref(sizeC), C_sme(sizeC);
    std::vector<int8_t> pack_A(sizeA), pack_B(sizeB);

    // 只验证第0个模数
    part2_cpu_original(m, n, k, 1, A8i, B8i, C_ref);

    std::fill(C_sme.begin(), C_sme.end(), 0);
    oz2::cpu::sme::gemm_int8_os2(
        m, n, k,
        A8i.data(), B8i.data(), C_sme.data(),
        pack_A.data(), pack_B.data()
    );

    int errors = 0;
    for (size_t i = 0; i < sizeC; ++i)
        if (C_ref[i] != C_sme[i]) ++errors;

    return errors == 0;
}

// =============================================================================
// 单个规模的完整 benchmark
// =============================================================================
struct BenchResult {
    double ms_cpu;      // 原始三重循环
    double ms_sme;      // SME
    double ms_cblas;    // cblas_sgemm FP32
    double speedup_vs_cpu;
    double speedup_vs_cblas;
    double gops_sme;
};

static BenchResult run_bench(
    size_t m, size_t n, size_t k,
    size_t num_moduli,
    int warmup, int iters
) {
    const size_t sizeA = m * k;
    const size_t sizeB = n * k;
    const size_t sizeC = m * n;

    std::mt19937 rng(123);
    std::uniform_int_distribution<int> dist_i(-3, 3);
    std::uniform_real_distribution<float> dist_f(-3.0f, 3.0f);

    // INT8 数据
    std::vector<int8_t> A8i(num_moduli * sizeA);
    std::vector<int8_t> B8i(num_moduli * sizeB);
    for (auto& v : A8i) v = (int8_t)dist_i(rng);
    for (auto& v : B8i) v = (int8_t)dist_i(rng);

    // FP32 数据（cblas 用）
    std::vector<float> Afp(num_moduli * sizeA);
    std::vector<float> Bfp(num_moduli * sizeB);
    for (auto& v : Afp) v = dist_f(rng);
    for (auto& v : Bfp) v = dist_f(rng);

    std::vector<int32_t> C32i(sizeC);
    std::vector<float>   Cfp(sizeC);
    std::vector<int8_t>  pack_A(sizeA), pack_B(sizeB);

    // ── 原始 CPU ────────────────────────────────────────────────
    for (int i = 0; i < warmup; ++i)
        part2_cpu_original(m, n, k, num_moduli, A8i, B8i, C32i);

    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
        part2_cpu_original(m, n, k, num_moduli, A8i, B8i, C32i);
    double ms_cpu = Ms(Clock::now() - t0).count() / iters;

    // ── SME ─────────────────────────────────────────────────────
    for (int i = 0; i < warmup; ++i)
        part2_sme(m, n, k, num_moduli, A8i, B8i, C32i, pack_A, pack_B);

    t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
        part2_sme(m, n, k, num_moduli, A8i, B8i, C32i, pack_A, pack_B);
    double ms_sme = Ms(Clock::now() - t0).count() / iters;

    // ── cblas_sgemm FP32 ────────────────────────────────────────
    for (int i = 0; i < warmup; ++i)
        part2_cblas_fp32(m, n, k, num_moduli, Afp, Bfp, Cfp);

    t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
        part2_cblas_fp32(m, n, k, num_moduli, Afp, Bfp, Cfp);
    double ms_cblas = Ms(Clock::now() - t0).count() / iters;

    // 理论 Ops（每模数 2×m×n×k MAC，共 num_moduli 个）
    double total_ops = 2.0 * m * n * k * num_moduli;
    double gops_sme  = total_ops / 1e9 / (ms_sme / 1000.0);

    return {
        ms_cpu, ms_sme, ms_cblas,
        ms_cpu / ms_sme,
        ms_cblas / ms_sme,
        gops_sme
    };
}

// =============================================================================
// main
// =============================================================================
int main() {
    printf("=======================================================\n");
    printf("  OS II Part2 三版本对比 Benchmark\n");
    printf("  原始CPU vs cblas_sgemm(FP32) vs SME INT8\n");
    printf("=======================================================\n\n");

    printf("[硬件] SVL = %d 字节\n\n", get_svl_bytes());

    // ── 正确性验证 ────────────────────────────────────────────────
    printf("── 正确性验证（SME vs 标量）──\n");
    struct VerifyCase { size_t m, n, k; };
    for (auto& vc : (VerifyCase[]){
        {64, 64, 64}, {256, 256, 256}, {1024, 1024, 1024}
    }) {
        if (!oz2::cpu::sme::sme_compatible(vc.m, vc.n, vc.k)) {
            printf("  [SKIP] %zux%zux%zu (维度不对齐)\n", vc.m, vc.n, vc.k);
            continue;
        }
        bool ok = verify_correctness(vc.m, vc.n, vc.k, 4);
        printf("  [%s] %zux%zux%zu\n", ok ? "PASS ✅" : "FAIL ❌", vc.m, vc.n, vc.k);
    }

    // ── 性能 Benchmark ────────────────────────────────────────────
    printf("\n── Part2 性能对比（num_moduli=14）──\n");
    printf("注：cblas 使用 FP32 而非 INT8，精度/速度均不同\n\n");

    const int NUM_MODULI = 14;

    printf("%-14s %10s %10s %10s %10s %10s %10s\n",
           "规模(m=n=k)", "CPU(ms)", "SME(ms)", "cblas(ms)",
           "SME GOPS", "vs CPU", "vs cblas");
    printf("%-14s %10s %10s %10s %10s %10s %10s\n",
           "----------", "-------", "-------", "--------",
           "--------", "------", "--------");

    // 小规模快速测试
    struct BenchCase { size_t m, n, k; int warmup, iters; };
    BenchCase cases[] = {
        {64,   64,   64,   5, 100},
        {128,  128,  128,  5,  50},
        {256,  256,  256,  5,  30},
        {512,  512,  512,  3,  10},
        {1024, 1024, 1024, 2,   5},
        {2048, 2048, 2048, 2,   5},
        {4096, 4096, 4096, 2,   5},
        {8192, 8192, 8192, 2,   5},

    };

    for (auto& c : cases) {
        // 大规模标量太慢，限制 iters
        int cpu_iters = (c.m >= 512) ? 2 : c.iters;
        int cpu_warmup = (c.m >= 512) ? 1 : c.warmup;

        // 单独测标量（因为可能很慢）
        const size_t sizeA = c.m * c.k;
        const size_t sizeB = c.n * c.k;
        std::vector<int8_t> A8i(NUM_MODULI * sizeA);
        std::vector<int8_t> B8i(NUM_MODULI * sizeB);
        std::vector<float> Afp(NUM_MODULI * sizeA);
        std::vector<float> Bfp(NUM_MODULI * sizeB);
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> di(-3, 3);
        std::uniform_real_distribution<float> df(-3.0f, 3.0f);
        for (auto& v : A8i) v = (int8_t)di(rng);
        for (auto& v : B8i) v = (int8_t)di(rng);
        for (auto& v : Afp) v = df(rng);
        for (auto& v : Bfp) v = df(rng);

        std::vector<int32_t> C32i(c.m * c.n);
        std::vector<float>   Cfp(c.m * c.n);
        std::vector<int8_t>  pA(sizeA), pB(sizeB);

        // CPU warmup + bench
        for (int i = 0; i < cpu_warmup; ++i)
            part2_cpu_original(c.m, c.n, c.k, NUM_MODULI, A8i, B8i, C32i);
        auto t0 = Clock::now();
        for (int i = 0; i < cpu_iters; ++i)
            part2_cpu_original(c.m, c.n, c.k, NUM_MODULI, A8i, B8i, C32i);
        double ms_cpu = Ms(Clock::now() - t0).count() / cpu_iters;

        // SME warmup + bench
        for (int i = 0; i < c.warmup; ++i)
            part2_sme(c.m, c.n, c.k, NUM_MODULI, A8i, B8i, C32i, pA, pB);
        t0 = Clock::now();
        for (int i = 0; i < c.iters; ++i)
            part2_sme(c.m, c.n, c.k, NUM_MODULI, A8i, B8i, C32i, pA, pB);
        double ms_sme = Ms(Clock::now() - t0).count() / c.iters;

        // cblas warmup + bench
        for (int i = 0; i < c.warmup; ++i)
            part2_cblas_fp32(c.m, c.n, c.k, NUM_MODULI, Afp, Bfp, Cfp);
        t0 = Clock::now();
        for (int i = 0; i < c.iters; ++i)
            part2_cblas_fp32(c.m, c.n, c.k, NUM_MODULI, Afp, Bfp, Cfp);
        double ms_cblas = Ms(Clock::now() - t0).count() / c.iters;

        double total_ops = 2.0 * c.m * c.n * c.k * NUM_MODULI;
        double gops = total_ops / 1e9 / (ms_sme / 1000.0);

        char label[24];
        snprintf(label, sizeof(label), "%zu×%zu×%zu", c.m, c.n, c.k);
        printf("%-14s %10.2f %10.3f %10.3f %10.1f %9.1f× %9.1f×\n",
               label,
               ms_cpu, ms_sme, ms_cblas,
               gops,
               ms_cpu / ms_sme,
               ms_cblas / ms_sme);
    }

    // ── 打包开销分析 ──────────────────────────────────────────────
    printf("\n── 打包开销分析（1024×1024 单次）──\n");
    {
        const size_t M = 1024, K = 1024, N = 1024;
        std::vector<int8_t> A(M*K), B(N*K), pA(M*K), pB(N*K);

        auto t0 = Clock::now();
        for (int i = 0; i < 20; ++i) {
            oz2::cpu::sme::pack_A_fast((int)M, (int)K, A.data(), pA.data());
        }
        double ms_packA = Ms(Clock::now() - t0).count() / 20;

        t0 = Clock::now();
        for (int i = 0; i < 20; ++i) {
            oz2::cpu::sme::pack_B_os2_fast((int)N, (int)K, B.data(), pB.data());
        }
        double ms_packB = Ms(Clock::now() - t0).count() / 20;

        printf("  pack_A(1024×1024): %.3f ms\n", ms_packA);
        printf("  pack_B(1024×1024): %.3f ms\n", ms_packB);
        printf("  14次打包合计: %.3f ms\n", (ms_packA + ms_packB) * 14);
        printf("  （打包与 GEMM 的比例反映集成优化空间）\n");
    }

    // ── OS II 端到端估算 ─────────────────────────────────────────
    printf("\n── OS II 端到端开销估算（N=1024, s=14）──\n");
    printf("  Part1  (scaling):          ~74.6 ms  [待 GCD 并行优化]\n");
    printf("  Part2  (SME INT8 GEMM):    待测 ms   [本 benchmark]\n");
    printf("  Part3+4 (inv scaling+CRT): ~10.0 ms\n");
    printf("  cblas_sgemm 参考:           ~5.44 ms\n");
    printf("\n");
    printf("  目标：端到端 < 30ms（相当于 cblas 的 5.5×）\n");

    return 0;
}


// // =============================================================================
// // bench_os2_v2.cpp — 优化版 Benchmark（分离打包开销 + v3 汇编测试）
// // =============================================================================
// //
// // 编译命令：
// //   # 使用 v2 汇编（验证对照）：
// //   clang++ -std=c++17 -O3 -march=armv9-a+sme \
// //       bench_os2_v2.cpp sme_gemm_v2.s -framework Accelerate -o bench_v2
// //
// //   # 使用 v3 汇编（循环展开 + 指针递增）：
// //   clang++ -std=c++17 -O3 -march=armv9-a+sme \
// //       bench_os2_v2.cpp sme_gemm_v3.s -framework Accelerate -o bench_v3
// //
// // =============================================================================

// #include <cstdint>
// #include <cstdlib>
// #include <cstring>
// #include <cstdio>
// #include <cassert>
// #include <chrono>
// #include <vector>
// #include <random>
// #include <numeric>

// #ifdef __APPLE__
//     #include <Accelerate/Accelerate.h>
// #else
//     #include <cblas.h>
// #endif

// #include "../src/sme/sme_gemm_os2.hpp"

// using Clock = std::chrono::high_resolution_clock;
// using Ms    = std::chrono::duration<double, std::milli>;

// static inline int get_svl() {
//     int s = 0;
//     __asm__ volatile("rdsvl %0, #1" : [s]"=r"(s));
//     return s;
// }

// // =============================================================================
// // 三种 Part2 实现
// // =============================================================================

// // 1. 原始三重循环
// static double bench_cpu(
//     size_t m, size_t n, size_t k, size_t S,
//     const std::vector<int8_t>& A8i,
//     const std::vector<int8_t>& B8i,
//     std::vector<int32_t>& C32i,
//     int warmup, int iters
// ) {
//     const size_t sA = m*k, sB = n*k;
//     auto run = [&]() {
//         for (size_t i = 0; i < S; ++i) {
//             const int8_t* Ai = A8i.data() + i*sA;
//             const int8_t* Bi = B8i.data() + i*sB;
//             std::fill(C32i.begin(), C32i.end(), 0);
//             for (size_t r = 0; r < m; ++r) {
//                 const int8_t* ar = Ai + r*k;
//                 int32_t*      cr = C32i.data() + r*n;
//                 for (size_t c = 0; c < n; ++c) {
//                     const int8_t* br = Bi + c*k;
//                     int32_t acc = 0;
//                     #pragma clang loop vectorize(enable)
//                     for (size_t t = 0; t < k; ++t) acc += (int32_t)ar[t]*(int32_t)br[t];
//                     cr[c] = acc;
//                 }
//             }
//         }
//     };
//     for (int i = 0; i < warmup; ++i) run();
//     auto t0 = Clock::now();
//     for (int i = 0; i < iters; ++i) run();
//     return Ms(Clock::now()-t0).count() / iters;
// }

// // 2. SME v2（含打包，对应现有实现）
// static double bench_sme_with_pack(
//     size_t m, size_t n, size_t k, size_t S,
//     const std::vector<int8_t>& A8i,
//     const std::vector<int8_t>& B8i,
//     std::vector<int32_t>& C32i,
//     std::vector<int8_t>& pA, std::vector<int8_t>& pB,
//     int warmup, int iters
// ) {
//     const size_t sA = m*k, sB = n*k;
//     auto run = [&]() {
//         for (size_t i = 0; i < S; ++i) {
//             oz2::cpu::sme::pack_A_fast((int)m,(int)k, A8i.data()+i*sA, pA.data());
//             oz2::cpu::sme::pack_B_os2_fast((int)n,(int)k, B8i.data()+i*sB, pB.data());
//             sme_int8_gemm(pA.data(), pB.data(), C32i.data(), (int)m,(int)k,(int)n);
//         }
//     };
//     for (int i = 0; i < warmup; ++i) run();
//     auto t0 = Clock::now();
//     for (int i = 0; i < iters; ++i) run();
//     return Ms(Clock::now()-t0).count() / iters;
// }

// // 3. SME v2（B 预打包，只在循环内打包 A）
// static double bench_sme_prepack_B(
//     size_t m, size_t n, size_t k, size_t S,
//     const std::vector<int8_t>& A8i,
//     const std::vector<int8_t>& B8i_packed_all,  // 已预打包
//     std::vector<int32_t>& C32i,
//     std::vector<int8_t>& pA,
//     int warmup, int iters
// ) {
//     const size_t sA = m*k, sB = n*k;
//     auto run = [&]() {
//         for (size_t i = 0; i < S; ++i) {
//             oz2::cpu::sme::pack_A_fast((int)m,(int)k, A8i.data()+i*sA, pA.data());
//             sme_int8_gemm(pA.data(), B8i_packed_all.data()+i*sB,
//                              C32i.data(), (int)m,(int)k,(int)n);
//         }
//     };
//     for (int i = 0; i < warmup; ++i) run();
//     auto t0 = Clock::now();
//     for (int i = 0; i < iters; ++i) run();
//     return Ms(Clock::now()-t0).count() / iters;
// }

// // 4. SME：仅 GEMM（无打包，测量纯计算时间）
// static double bench_sme_pure_gemm(
//     size_t m, size_t n, size_t k, size_t S,
//     const std::vector<int8_t>& pA_all,  // 已预打包 A
//     const std::vector<int8_t>& pB_all,  // 已预打包 B
//     std::vector<int32_t>& C32i,
//     int warmup, int iters
// ) {
//     const size_t sA = m*k, sB = n*k;
//     auto run = [&]() {
//         for (size_t i = 0; i < S; ++i) {
//             sme_int8_gemm(pA_all.data()+i*sA, pB_all.data()+i*sB,
//                              C32i.data(), (int)m,(int)k,(int)n);
//         }
//     };
//     for (int i = 0; i < warmup; ++i) run();
//     auto t0 = Clock::now();
//     for (int i = 0; i < iters; ++i) run();
//     return Ms(Clock::now()-t0).count() / iters;
// }

// // 5. cblas_sgemm FP32
// static double bench_cblas(
//     size_t m, size_t n, size_t k, size_t S,
//     const std::vector<float>& Afp,
//     const std::vector<float>& Bfp,
//     std::vector<float>& Cfp,
//     int warmup, int iters
// ) {
//     const size_t sA = m*k, sB = n*k;
//     auto run = [&]() {
//         for (size_t i = 0; i < S; ++i) {
//             cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
//                         (int)m,(int)n,(int)k, 1.0f,
//                         Afp.data()+i*sA,(int)k,
//                         Bfp.data()+i*sB,(int)k,
//                         0.0f, Cfp.data(),(int)n);
//         }
//     };
//     for (int i = 0; i < warmup; ++i) run();
//     auto t0 = Clock::now();
//     for (int i = 0; i < iters; ++i) run();
//     return Ms(Clock::now()-t0).count() / iters;
// }

// // =============================================================================
// // 正确性验证
// // =============================================================================
// static bool verify(size_t m, size_t n, size_t k) {
//     std::mt19937 rng(42);
//     std::uniform_int_distribution<int> d(-5,5);
//     std::vector<int8_t> A(m*k), B(n*k), pA(m*k), pB(n*k);
//     std::vector<int32_t> Cref(m*n,0), Csme(m*n,0);
//     for (auto& v : A) v = d(rng);
//     for (auto& v : B) v = d(rng);

//     // 标量参考
//     for (size_t r=0;r<m;++r)
//         for (size_t c=0;c<n;++c) {
//             int32_t acc=0;
//             for (size_t t=0;t<k;++t) acc+=(int32_t)A[r*k+t]*(int32_t)B[c*k+t];
//             Cref[r*n+c]=acc;
//         }

//     // SME
//     oz2::cpu::sme::pack_A_fast((int)m,(int)k,A.data(),pA.data());
//     oz2::cpu::sme::pack_B_os2_fast((int)n,(int)k,B.data(),pB.data());
//     sme_int8_gemm(pA.data(),pB.data(),Csme.data(),(int)m,(int)k,(int)n);

//     int err=0;
//     for (size_t i=0;i<m*n;++i) if(Cref[i]!=Csme[i]) ++err;
//     return err==0;
// }

// // =============================================================================
// // main
// // =============================================================================
// int main() {
//     printf("=======================================================\n");
//     printf("  OS II Part2 优化分析 Benchmark\n");
//     printf("  量化打包开销 vs 纯 SME 计算开销\n");
//     printf("=======================================================\n\n");
//     printf("[硬件] SVL = %d 字节\n\n", get_svl());

//     // ── 正确性 ──────────────────────────────────────────────────
//     printf("── 正确性验证 ──\n");
//     for (auto [m,n,k] : std::initializer_list<std::tuple<int,int,int>>{
//         {64,64,64},{256,256,256},{1024,1024,1024}}) {
//         bool ok = verify(m,n,k);
//         printf("  [%s] %d×%d×%d\n", ok?"PASS ✅":"FAIL ❌", m,n,k);
//     }

//     // ── 性能：开销拆解 ────────────────────────────────────────────
//     printf("\n── Part2 开销拆解（S=14模数）──\n");
//     printf("展示：pack_A+B | 仅pack_A(B预打包) | 纯GEMM | 总开销对比\n\n");

//     const size_t S = 14;

//     struct Case { size_t m,n,k; int wu,it; };
//     for (auto& c : (Case[]){
//         {64,  64,  64,  5, 100},
//         {128, 128, 128, 5,  50},
//         {256, 256, 256, 5,  20},
//         {512, 512, 512, 3,  10},
//         {1024,1024,1024,2,   3},
//     }) {
//         size_t sA=c.m*c.k, sB=c.n*c.k, sC=c.m*c.n;
//         std::mt19937 rng(42);
//         std::uniform_int_distribution<int> di(-3,3);
//         std::uniform_real_distribution<float> df(-3,3);

//         std::vector<int8_t> A8i(S*sA), B8i(S*sB);
//         std::vector<int8_t> pA(sA), pB(sB);
//         std::vector<int8_t> pA_all(S*sA), pB_all(S*sB); // 全部预打包
//         std::vector<float>  Afp(S*sA), Bfp(S*sB), Cfp(sC);
//         std::vector<int32_t> C32i(sC);

//         for (auto& v : A8i) v=(int8_t)di(rng);
//         for (auto& v : B8i) v=(int8_t)di(rng);
//         for (auto& v : Afp) v=df(rng);
//         for (auto& v : Bfp) v=df(rng);

//         // 预打包所有 A 和 B
//         if (oz2::cpu::sme::sme_compatible(c.m,c.n,c.k)) {
//             for (size_t i=0;i<S;++i) {
//                 oz2::cpu::sme::pack_A_fast((int)c.m,(int)c.k,
//                     A8i.data()+i*sA, pA_all.data()+i*sA);
//                 oz2::cpu::sme::pack_B_os2_fast((int)c.n,(int)c.k,
//                     B8i.data()+i*sB, pB_all.data()+i*sB);
//             }
//         }

//         // 打包 B（一次性，模拟 OS II 集成后的行为）
//         auto t0 = Clock::now();
//         for (int r=0;r<c.wu;++r)
//             for (size_t i=0;i<S;++i)
//                 oz2::cpu::sme::pack_B_os2_fast((int)c.n,(int)c.k,
//                     B8i.data()+i*sB, pB_all.data()+i*sB);
//         t0 = Clock::now();
//         for (int r=0;r<c.it;++r)
//             for (size_t i=0;i<S;++i)
//                 oz2::cpu::sme::pack_B_os2_fast((int)c.n,(int)c.k,
//                     B8i.data()+i*sB, pB_all.data()+i*sB);
//         double ms_packB_all = Ms(Clock::now()-t0).count()/c.it;

//         double ms_cpu   = bench_cpu(c.m,c.n,c.k,S,A8i,B8i,C32i, c.wu, c.it);
//         double ms_both  = bench_sme_with_pack(c.m,c.n,c.k,S,A8i,B8i,C32i,pA,pB, c.wu,c.it);
//         double ms_preB  = bench_sme_prepack_B(c.m,c.n,c.k,S,A8i,pB_all,C32i,pA, c.wu,c.it);
//         double ms_pure  = bench_sme_pure_gemm(c.m,c.n,c.k,S,pA_all,pB_all,C32i, c.wu,c.it);
//         double ms_cblas = bench_cblas(c.m,c.n,c.k,S,Afp,Bfp,Cfp, c.wu,c.it);

//         double ops  = 2.0*c.m*c.n*c.k*S;
//         double gops = ops/1e9/(ms_pure/1000.0);

//         printf("── %zux%zux%zu (S=%zu) ──\n", c.m,c.n,c.k,S);
//         printf("  CPU 三重循环:          %8.2f ms\n", ms_cpu);
//         printf("  SME + packA+B:         %8.3f ms  (vs CPU: %.1f×)\n",
//                ms_both, ms_cpu/ms_both);
//         printf("  SME + 仅packA(B预打包):%8.3f ms  (vs CPU: %.1f×)\n",
//                ms_preB, ms_cpu/ms_preB);
//         printf("  SME 纯计算(全预打包):  %8.3f ms  (vs CPU: %.1f×, %.1f GOPS)\n",
//                ms_pure, ms_cpu/ms_pure, gops);
//         printf("  B预打包14次开销:       %8.3f ms  (每模数: %.3f ms)\n",
//                ms_packB_all, ms_packB_all/S);
//         printf("  cblas_sgemm FP32:      %8.3f ms\n", ms_cblas);
//         printf("  打包占SME总时间: packA=%.1f%% packB=%.1f%%\n",
//                (ms_preB-ms_pure)/ms_both*100,
//                (ms_both-ms_preB)/ms_both*100);
//         printf("\n");
//     }

//     // ── OS II 集成建议 ────────────────────────────────────────────
//     printf("── OS II 集成建议 ──\n");
//     printf("\n");
//     printf("根据上面的数据，集成策略如下：\n\n");
//     printf("场景A: B 矩阵在多次调用间不变（典型滤波器场景）\n");
//     printf("  → 首次调用时预打包所有模数的 B8i\n");
//     printf("  → 后续调用只需打包 A（节省 S × pack_B 开销）\n");
//     printf("  → 实现：在 OS II 对象中缓存 packed_B\n\n");
//     printf("场景B: A、B 每次调用都变化（通用矩阵乘）\n");
//     printf("  → 当前实现已是最优\n");
//     printf("  → 可考虑 GCD 并行打包（pack_A 和 pack_B 并行）\n\n");
//     printf("打包时间参考（1024×1024 per modulus）：\n");
//     printf("  pack_A: ~4ms\n");
//     printf("  pack_B: ~4ms\n");
//     printf("  合计14模数: ~120ms（与 Part1 scaling 74ms 量级相同）\n\n");
//     printf("结论：若 B 可缓存，端到端 = Part1(74ms) + packA×14 + GEMM×14 + Part3+4(10ms)\n");
//     printf("      目标端到端 ≈ 74 + 56 + 2 + 10 = 142ms → 还需优化 Part1\n");

//     return 0;
// }