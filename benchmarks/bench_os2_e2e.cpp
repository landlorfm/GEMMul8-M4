// =============================================================================
// bench_os2_e2e.cpp — OS II 端到端四后端对比 Benchmark
// =============================================================================
//
// 测量完整 gemm_os2_fp64 的端到端时间（含 Part1 + Part2 + Part3+4）
// 同时单独隔离 Part2 开销，便于分析各部分贡献
//
// 编译：
//   clang++ -std=c++17 -O3 -march=armv9-a+sme \
//       bench_os2_e2e.cpp sme_gemm_v3.s \
//       -framework Accelerate -I. -I../common -o bench_os2_e2e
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

#ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
#else
    #include <cblas.h>
#endif

#include "../src/cpu/cpu_gemm_os2_multi.cpp"   // 包含所有后端实现

using namespace oz2::cpu;
using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;

// static inline int get_svl() {
//     int s = 0; __asm__ volatile("rdsvl %w[s], #1\n" : [s]"=r"(s)); return s;
// }

static inline int get_svl() {
    int svl = 0;
    // 读取向量长度，乘以 1 倍
    __asm__ volatile("rdsvl %0, #1" : "=r"(svl));
    return svl;
}

// =============================================================================
// 工具：生成随机 FP64 矩阵
// =============================================================================
static void rand_matrix(std::vector<double>& M, double lo, double hi) {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> d(lo, hi);
    for (auto& v : M) v = d(rng);
}

// =============================================================================
// 工具：计算两个 FP64 矩阵的最大相对误差
// =============================================================================
static double max_rel_err(
    const std::vector<double>& A,
    const std::vector<double>& B
) {
    double max_err = 0.0;
    for (size_t i = 0; i < A.size(); ++i) {
        double ref  = std::abs(B[i]);
        double diff = std::abs(A[i] - B[i]);
        double err  = (ref > 1e-10) ? diff / ref : diff;
        max_err = std::max(max_err, err);
    }
    return max_err;
}

// =============================================================================
// 单次端到端 Benchmark（含正确性检查）
// =============================================================================
struct E2EResult {
    double ms_e2e;        // 端到端时间（含 Part1/2/3+4）
    double ms_part2_only; // 隔离的 Part2 时间（pack + gemm，不含 mod）
    double max_rel_err_vs_scalar;
    bool   correct;
};

// 隔离测量 Part2（只含 pack + gemm，不含 conv32i_2_8i）
static double bench_part2_isolated(
    size_t m, size_t n, size_t k, size_t num_moduli,
    const std::vector<int8_t>& A8i,
    const std::vector<int8_t>& B8i,
    GemmBackend backend,
    int warmup, int iters,
    std::vector<int8_t>* cached_B_packed = nullptr
) {
    const size_t sA = m*k, sB = n*k, sC = m*n;
    std::vector<int32_t> C32i(sC);
    std::vector<int8_t>  pA(sA), pB(sB);
    std::vector<float>   Afp(sA), Bfp(sB), Cfp(sC);

    auto run = [&]() {
        for (size_t i = 0; i < num_moduli; ++i) {
            const int8_t* Ai = A8i.data() + i * sA;
            const int8_t* Bi = B8i.data() + i * sB;

            switch (backend) {
            case GemmBackend::SCALAR:
                std::fill(C32i.begin(), C32i.end(), 0);
                for (size_t r=0; r<m; ++r) {
                    const int8_t* ar = Ai+r*k;
                    int32_t* cr = C32i.data()+r*n;
                    for (size_t c=0; c<n; ++c) {
                        const int8_t* br = Bi+c*k;
                        int32_t acc=0;
                        for (size_t t=0; t<k; ++t) acc+=(int32_t)ar[t]*(int32_t)br[t];
                        cr[c]=acc;
                    }
                }
                break;

            case GemmBackend::CBLAS:
                for (size_t j=0; j<sA; ++j) Afp[j]=(float)Ai[j];
                for (size_t j=0; j<sB; ++j) Bfp[j]=(float)Bi[j];
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            (int)m,(int)n,(int)k, 1.0f,
                            Afp.data(),(int)k, Bfp.data(),(int)k,
                            0.0f, Cfp.data(),(int)n);
                for (size_t j=0; j<sC; ++j) C32i[j]=(int32_t)Cfp[j];
                break;

            case GemmBackend::SME:
                oz2::cpu::sme::gemm_int8_os2(m,n,k,Ai,Bi,C32i.data(),pA.data(),pB.data());
                break;

            case GemmBackend::SME_PREPACK_B:
                if (cached_B_packed) {
                    oz2::cpu::sme::gemm_int8_os2_prepack(
                        m,n,k, Ai,
                        cached_B_packed->data()+i*sB,
                        C32i.data(), pA.data());
                }
                break;
            }
        }
    };

    for (int i=0; i<warmup; ++i) run();
    auto t0 = Clock::now();
    for (int i=0; i<iters; ++i) run();
    return Ms(Clock::now()-t0).count() / iters;
}

// =============================================================================
// 主 Benchmark
// =============================================================================
int main() {
    printf("=======================================================\n");
    printf("  OS II 端到端四后端对比 Benchmark\n");
    printf("  SCALAR | CBLAS_FP32 | SME_INT8 | SME_INT8+PrepackB\n");
    printf("=======================================================\n\n");
    printf("[硬件] SVL = %d 字节\n\n", get_svl());

    const unsigned NUM_MODULI = 14;
    const bool FASTMODE = true;

    // ── 正确性验证（所有后端结果应一致）────────────────────────
    printf("── 正确性验证（vs SCALAR 基准）──\n");
    {
        const size_t m=256, n=256, k=256;
        std::vector<double> A(m*k), B(k*n), C_scalar(m*n), C_test(m*n);
        rand_matrix(A, -1.0, 1.0);
        rand_matrix(B, -1.0, 1.0);

        // 标量基准
        gemm_os2_fp64_multi(m,n,k, A.data(),k, B.data(),n,
                            C_scalar.data(),n, NUM_MODULI,
                            1.0, 0.0, FASTMODE, GemmBackend::SCALAR);

        // 验证其他后端
        for (auto [name, backend] : std::initializer_list<std::pair<const char*, GemmBackend>>{
            {"CBLAS_FP32",  GemmBackend::CBLAS},
            {"SME_INT8",    GemmBackend::SME},
        }) {
            gemm_os2_fp64_multi(m,n,k, A.data(),k, B.data(),n,
                                C_test.data(),n, NUM_MODULI,
                                1.0, 0.0, FASTMODE, backend);
            double err = max_rel_err(C_test, C_scalar);
            // OS II 本身有量化误差，两个后端的误差应该完全相同
            // （因为 Part2 的 int32 结果相同）
            printf("  %-20s max_rel_err = %.2e  [%s]\n",
                   name, err, err < 1e-10 ? "EXACT ✅" : "DIFF ⚠️");
        }

        // SME_PREPACK_B
        std::vector<int8_t> cached_B;
        bool B_valid = false;
        gemm_os2_fp64_multi(m,n,k, A.data(),k, B.data(),n,
                            C_test.data(),n, NUM_MODULI,
                            1.0, 0.0, FASTMODE, GemmBackend::SME_PREPACK_B,
                            &cached_B, &B_valid);
        double err = max_rel_err(C_test, C_scalar);
        printf("  %-20s max_rel_err = %.2e  [%s]\n",
               "SME_PREPACK_B", err, err < 1e-10 ? "EXACT ✅" : "DIFF ⚠️");
    }

    // ── 端到端性能对比 ────────────────────────────────────────────
    printf("\n── 端到端性能（含 Part1 + Part2 + Part3+4）──\n\n");

    struct BenchCase { size_t m,n,k; int wu_slow, it_slow, wu_fast, it_fast; };
    BenchCase cases[] = {
        {64,   64,   64,   3, 20,  5, 200},
        {128,  128,  128,  3, 10,  5, 100},
        {256,  256,  256,  2,  5,  5,  50},
        {512,  512,  512,  1,  3,  3,  20},
        {1024, 1024, 1024, 1,  2,  2,   5},
        {2048, 2048, 2048, 1,  2,  2,   5},
        // {4096, 4096, 4096, 1,  2,  2,   5},
        // {8192, 8192, 8192, 1,  2,  2,   5},
    };

    // 表头
    printf("%-14s %12s %12s %12s %12s %12s\n",
           "规模", "SCALAR(ms)", "CBLAS(ms)", "SME(ms)",
           "SME+preB(ms)", "cblas vs SME");
    printf("%-14s %12s %12s %12s %12s %12s\n",
           "----", "----------", "--------", "-------",
           "------------", "------------");

    for (auto& c : cases) {
        std::vector<double> A(c.m*c.k), B(c.k*c.n), C(c.m*c.n);
        rand_matrix(A, -1.0, 1.0);
        rand_matrix(B, -1.0, 1.0);

        std::vector<int8_t> cached_B;
        bool B_valid = false;

        auto bench_backend = [&](GemmBackend be, int wu, int it) -> double {
            // 预热（SME_PREPACK_B 第一次会填充缓存）
            for (int i=0; i<wu; ++i)
                gemm_os2_fp64_multi(c.m,c.n,c.k, A.data(),c.k, B.data(),c.n,
                                    C.data(),c.n, NUM_MODULI,
                                    1.0, 0.0, FASTMODE, be,
                                    &cached_B, &B_valid);
            auto t0 = Clock::now();
            for (int i=0; i<it; ++i)
                gemm_os2_fp64_multi(c.m,c.n,c.k, A.data(),c.k, B.data(),c.n,
                                    C.data(),c.n, NUM_MODULI,
                                    1.0, 0.0, FASTMODE, be,
                                    &cached_B, &B_valid);
            return Ms(Clock::now()-t0).count() / it;
        };

        // SCALAR（大矩阵少跑几次）
        double ms_scalar = bench_backend(GemmBackend::SCALAR,
                                         c.wu_slow, c.it_slow);
        double ms_cblas  = bench_backend(GemmBackend::CBLAS,
                                         c.wu_fast, c.it_fast);
        double ms_sme    = bench_backend(GemmBackend::SME,
                                         c.wu_fast, c.it_fast);
        B_valid = false;  // 强制重新打包，测量含首次打包的开销
        double ms_sme_pre = bench_backend(GemmBackend::SME_PREPACK_B,
                                          c.wu_fast, c.it_fast);

        char label[24];
        snprintf(label, sizeof(label), "%zux%zux%zu", c.m, c.n, c.k);
        printf("%-14s %12.2f %12.3f %12.3f %12.3f %11.1f×\n",
               label,
               ms_scalar, ms_cblas, ms_sme, ms_sme_pre,
               ms_cblas / ms_sme);
    }

    // ── 隔离 Part2 开销（生成 A8i/B8i 直接测量）─────────────────
    printf("\n── 隔离 Part2 开销（不含 Part1/3+4）──\n\n");
    printf("%-14s %12s %12s %12s %12s\n",
           "规模", "SCALAR(ms)", "CBLAS(ms)", "SME(ms)", "SME+preB(ms)");
    printf("%-14s %12s %12s %12s %12s\n",
           "----", "----------", "--------", "-------", "------------");

    for (auto& c : cases) {
        const size_t sA = c.m*c.k, sB = c.n*c.k;
        std::vector<int8_t> A8i(NUM_MODULI*sA), B8i(NUM_MODULI*sB);
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> di(-5,5);
        for (auto& v : A8i) v=(int8_t)di(rng);
        for (auto& v : B8i) v=(int8_t)di(rng);

        // 预打包 B（SME_PREPACK_B 用）
        std::vector<int8_t> B_packed(NUM_MODULI*sB);
        if (oz2::cpu::sme::sme_compatible(c.m,c.n,c.k)) {
            oz2::cpu::sme::prepare_B_packed(
                NUM_MODULI, c.n, c.k, B8i.data(), B_packed.data());
        }

        int wu_s = c.wu_slow, it_s = c.it_slow;
        int wu_f = c.wu_fast, it_f = c.it_fast;

        double ms_s = bench_part2_isolated(c.m,c.n,c.k,NUM_MODULI,
                          A8i,B8i,GemmBackend::SCALAR,wu_s,it_s);
        double ms_c = bench_part2_isolated(c.m,c.n,c.k,NUM_MODULI,
                          A8i,B8i,GemmBackend::CBLAS,wu_f,it_f);
        double ms_sme = bench_part2_isolated(c.m,c.n,c.k,NUM_MODULI,
                          A8i,B8i,GemmBackend::SME,wu_f,it_f);
        double ms_pre = bench_part2_isolated(c.m,c.n,c.k,NUM_MODULI,
                          A8i,B8i,GemmBackend::SME_PREPACK_B,wu_f,it_f,&B_packed);

        char label[24];
        snprintf(label,sizeof(label),"%zux%zux%zu",c.m,c.n,c.k);
        printf("%-14s %12.2f %12.3f %12.3f %12.3f\n",
               label, ms_s, ms_c, ms_sme, ms_pre);
    }

    // ── 端到端开销分解（1024×1024）────────────────────────────────
    printf("\n── 1024×1024 端到端开销分解 ──\n");
    {
        const size_t m=1024,n=1024,k=1024;
        std::vector<double> A(m*k), B(k*n), C(m*n);
        rand_matrix(A,-1.0,1.0); rand_matrix(B,-1.0,1.0);

        // 分段计时版（通过差值估算 Part1 和 Part3+4）
        // 用 cblas 和 SME 的端到端差来估算 Part2 差异
        std::vector<int8_t> cB; bool bv=false;
        auto t0=Clock::now();
        for(int i=0;i<3;++i)
            gemm_os2_fp64_multi(m,n,k,A.data(),k,B.data(),n,C.data(),n,
                                NUM_MODULI,1.0,0.0,FASTMODE,GemmBackend::SME,&cB,&bv);
        double ms_sme_e2e = Ms(Clock::now()-t0).count()/3;

        bv=false;
        t0=Clock::now();
        for(int i=0;i<3;++i)
            gemm_os2_fp64_multi(m,n,k,A.data(),k,B.data(),n,C.data(),n,
                                NUM_MODULI,1.0,0.0,FASTMODE,GemmBackend::CBLAS,&cB,&bv);
        double ms_cblas_e2e = Ms(Clock::now()-t0).count()/3;

        // 隔离 Part2
        const size_t sA=m*k, sB=n*k;
        std::vector<int8_t> A8i(NUM_MODULI*sA), B8i(NUM_MODULI*sB);
        std::mt19937 rng(42); std::uniform_int_distribution<int> di(-3,3);
        for(auto& v:A8i) v=(int8_t)di(rng); for(auto& v:B8i) v=(int8_t)di(rng);
        std::vector<int8_t> pA(sA),pB(sB);
        double ms_part2_sme   = bench_part2_isolated(m,n,k,NUM_MODULI,A8i,B8i,
                                    GemmBackend::SME,2,3);
        double ms_part2_cblas = bench_part2_isolated(m,n,k,NUM_MODULI,A8i,B8i,
                                    GemmBackend::CBLAS,2,3);

        double ms_part1_34 = ms_sme_e2e - ms_part2_sme;

        printf("\n  SME 端到端:    %.1f ms\n", ms_sme_e2e);
        printf("  cblas 端到端:  %.1f ms\n", ms_cblas_e2e);
        printf("\n  Part1+3+4 估算: %.1f ms  (端到端 - Part2)\n", ms_part1_34);
        printf("  Part2 SME:      %.1f ms\n", ms_part2_sme);
        printf("  Part2 CBLAS:    %.1f ms\n", ms_part2_cblas);
        printf("\n  cblas_dgemm 参考(单次): ~5.44 ms\n");
        printf("  目标比值: SME端到端 / cblas_dgemm = %.1f×\n",
               ms_sme_e2e / 5.44);
    }

    return 0;
}