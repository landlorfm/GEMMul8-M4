#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>
//#include "../src/sme/sme_kernel.h"

using namespace std;
using namespace std::chrono;

// extern "C" void sme_int8_gemm_adaptive(const int8_t* A, const int8_t* B, int32_t* C, int m, int k, int n);

// // 原有的 CPU 参考实现 (来自你的 cpu_gemm_os2_origin.cpp 逻辑)
// void cpu_reference_gemm(int M, int N, int K, const int8_t* A, const int8_t* B, int32_t* C) {
//     for (int i = 0; i < M; ++i) {
//         for (int j = 0; j < N; ++j) {
//             int32_t acc = 0;
//             #pragma clang loop vectorize(enable) interleave(enable)
//             for (int k = 0; k < K; ++k) {
//                 acc += (int32_t)A[i * K + k] * (int32_t)B[j * K + k]; //B[k * N + j];  // 假设 B 是转置的，如你代码所示
//             }
//             C[i * N + j] = acc;
//         }
//     }
// }

// int main() {
//     const int N = 512;
//     const size_t size_8 = N * N * sizeof(int8_t);
//     const size_t size_32 = N * N * sizeof(int32_t);

//     // 关键：使用 64 字节对齐内存
//     int8_t* h_A = (int8_t*)aligned_alloc(64, size_8);
//     int8_t* h_B = (int8_t*)aligned_alloc(64, size_8);
//     int32_t* res_cpu = (int32_t*)aligned_alloc(64, size_32);
//     int32_t* res_sme = (int32_t*)aligned_alloc(64, size_32);

//     // 初始化数据
//     for(int i=0; i<N*N; ++i) {
//         h_A[i] = rand() % 10;
//         h_B[i] = rand() % 10;
//     }

//     const int iterations = 100;

//     // --- Benchmark CPU ---
//     cout << "Running CPU Reference..." << endl;
//     auto start_cpu = high_resolution_clock::now();
//     for(int i=0; i<iterations; ++i) {
//         cpu_reference_gemm(N, N, N, h_A, h_B, res_cpu);
//     }
//     auto end_cpu = high_resolution_clock::now();
//     double cpu_time = duration<double, milli>(end_cpu - start_cpu).count() / iterations;

//     // --- Benchmark SME ---
//     cout << "Running SME Kernel..." << endl;
//     // 热身一次以稳定频率和模式切换
//     sme_int8_gemm_adaptive(h_A, h_B, res_sme,N, N, N); 
    
//     auto start_sme = high_resolution_clock::now();
//     for(int i=0; i<iterations; ++i) {
//         sme_int8_gemm_adaptive(h_A, h_B, res_sme,N, N, N);
//     }
//     auto end_sme = high_resolution_clock::now();
//     double sme_time = duration<double, milli>(end_sme - start_sme).count() / iterations;

//     // --- 验证结果 ---
//     bool match = true;
//     // printf("CPU: %d %d %d %d\n", res_cpu[0], res_cpu[1], res_cpu[2], res_cpu[3]);
//     // printf("SME: %d %d %d %d\n", res_sme[0], res_sme[1], res_sme[2], res_sme[3]);
//     for(int i=0; i<N*N; ++i) {
//         if(res_cpu[i] != res_sme[i]) {
//             match = false; 
//             printf("Mismatch at index %d (Row %d, Col %d): CPU=%d, SME=%d\n", 
//                i, i/N, i%N, res_cpu[i], res_sme[i]);
//             //break;
//         }
//     }

//     // --- 输出结果 ---
//     cout << fixed << setprecision(4);
//     cout << "\n[Benchmark Results - Matrix 256x256]" << endl;
//     cout << "CPU Time (Avg): " << cpu_time << " ms" << endl;
//     cout << "SME Time (Avg): " << sme_time << " ms" << endl;
//     cout << "Speedup: " << cpu_time / sme_time << "x" << endl;
//     cout << "Result Validation: " << (match ? "PASSED ✅" : "FAILED ❌") << endl;

//     // 计算 TOPS (Tera Operations Per Second)
//     double ops = 2.0 * N * N * N; // 乘法+加法
//     cout << "SME Throughput: " << (ops / (sme_time / 1000.0)) / 1e12 << " TOPS" << endl;

//     free(h_A); free(h_B); free(res_cpu); free(res_sme);
//     return 0;
// }

// #include <iostream>
// #include <vector>
// #include <cstdlib>
// #include <cstdio>
// #include <cstring>

// extern "C" void sme_int8_gemm_full(const int8_t* A, const int8_t* B, int32_t* C, int m, int k, int n);

// /**
//  * 适配当前核函数的 A Packing: 
//  * 实际上当前的核函数支持原生的 A 矩阵（行优先），
//  * 但为了确保 K 维度的对齐（16字节），我们做一个简单的线性拷贝。
//  */
// void pack_A_linear(int M, int K, const int8_t* src, int8_t* dst) {
//     for (int i = 0; i < M; ++i) {
//         for (int k = 0; k < K; ++k) {
//             dst[i * K + k] = src[i * K + k];
//         }
//     }
// }

// /**
//  * 适配当前核函数的 B Packing:
//  * 布局：[N/SVL][K/4][SVL][4]
//  * 确保 ld1b 加载的一个向量刚好覆盖 SVL 个列，且每个通道包含 4 个连续的 K
//  */
// void pack_B_for_current_kernel(int N, int K, const int8_t* src, int8_t* dst, int svl_elements) {
//     int idx = 0;
//     // 按列块(N)遍历，步长为 SVL (16)
//     for (int j = 0; j < N; j += svl_elements) {
//         // 按 K 维度遍历，步长为 4 (smopa 的基本单位)
//         for (int k = 0; k < K; k += 4) {
//             // 在 SVL 宽度内，每个通道放置该列对应的 4 个连续 K 元素
//             for (int s = 0; s < svl_elements; ++s) {
//                 for (int kk = 0; kk < 4; ++kk) {
//                     if ((j + s) < N && (k + kk) < K)
//                         dst[idx++] = src[(j + s) * K + (k + kk)];
//                     else
//                         dst[idx++] = 0;
//                 }
//             }
//         }
//     }
// }

// // CPU 参考实现：注意 B_orig 是典型的 [N][K] 布局
// void cpu_reference(int M, int N, int K, const int8_t* A, const int8_t* B_orig, int32_t* C) {
//     for (int i = 0; i < M; i++) {
//         for (int j = 0; j < N; j++) {
//             int32_t sum = 0;
//             for (int k = 0; k < K; k++) {
//                 sum += (int32_t)A[i * K + k] * (int32_t)B_orig[j * K + k];
//             }
//             C[i * N + j] = sum;
//         }
//     }
// }

// int main() {
//     // 为了方便观察对齐，使用 64 的倍数
//     const int M = 64, K = 64, N = 64; 
//     const int svl_elements = 16; 

//     // 分配内存
//     int8_t *h_A = (int8_t*)aligned_alloc(64, M * K);
//     int8_t *h_B = (int8_t*)aligned_alloc(64, N * K);
//     int8_t *h_A_packed = (int8_t*)aligned_alloc(64, M * K);
//     int8_t *h_B_packed = (int8_t*)aligned_alloc(64, N * K);
//     int32_t *h_C_cpu = (int32_t*)aligned_alloc(64, M * N * sizeof(int32_t));
//     int32_t *h_C_sme = (int32_t*)aligned_alloc(64, M * N * sizeof(int32_t));

//     // 初始化随机数据
//     for(int i=0; i<M*K; i++) h_A[i] = (rand() % 10) - 5;
//     for(int i=0; i<N*K; i++) h_B[i] = (rand() % 10) - 5;
//     memset(h_C_sme, 0, M * N * sizeof(int32_t));

//     // 执行 Packing
//     pack_A_linear(M, K, h_A, h_A_packed);
//     pack_B_for_current_kernel(N, K, h_B, h_B_packed, svl_elements);
    
//     // 计算参考结果
//     cpu_reference(M, N, K, h_A, h_B, h_C_cpu);

//     // 调用汇编内核
//     // 注意：这里的名称必须与汇编中的 .globl 一致 (通常 macOS 需要下划线前缀)
//     sme_int8_gemm_full(h_A_packed, h_B_packed, h_C_sme, M, K, N);

//     // 验证结果
//     int errors = 0;
//     for(int i=0; i<M*N; i++) {
//         if(h_C_cpu[i] != h_C_sme[i]) {
//             if(errors < 10) {
//                 int r = i / N;
//                 int c = i % N;
//                 printf("Error at [%d,%d]: CPU=%d, SME=%d\n", r, c, h_C_cpu[i], h_C_sme[i]);
//             }
//             errors++;
//         }
//     }

//     if (errors == 0) {
//         printf("PASSED ✅ (Dimensions: M=%d, K=%d, N=%d)\n", M, K, N);
//     } else {
//         printf("FAILED ❌ (%d total errors)\n", errors);
//     }

//     free(h_A); free(h_B); free(h_A_packed); free(h_B_packed); free(h_C_cpu); free(h_C_sme);
//     return 0;
// }






// =============================================================================
// test_sme_v2.cpp — SME v2 高性能内核测试 + Benchmark
// =============================================================================
//
// 编译命令：
//   clang++ -std=c++17 -O3 -march=armv9-a+sme \
//       test_sme_v2.cpp sme_gemm_v2.s -o test_sme_v2 && ./test_sme_v2
//
// 打包格式说明（与汇编内核严格对应）：
//
//   smopa za0.s 精确语义：
//     za0.s[i][j] += Σ_{e=0}^{3} z0.b[i*4+e] * z1.b[j*4+e]
//     i,j ∈ [0, SVL/4) = [0, 16)
//
//   因此 pack_A 的 64字节块排列为：
//     z0.b = [A[i_base+0][k:k+4], A[i_base+1][k:k+4], ..., A[i_base+15][k:k+4]]
//     每4字节 = 一行的4个连续K元素，共16行 × 4字节 = 64字节
//
//   pack_B 对 B 做转置后同理打包（B_T[j][k] = B[k][j]）：
//     z1.b = [B_T[j_base+0][k:k+4], ..., B_T[j_base+15][k:k+4]]
//           = [B[k:k+4][j_base+0], ..., B[k:k+4][j_base+15]]  (转置访问)
//
// =============================================================================

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cassert>
#include <chrono>
#include <cmath>

// ── 汇编内核声明 ────────────────────────────────────────────────
extern "C" void sme_int8_gemm_v2(
    const int8_t*  A_packed,
    const int8_t*  B_packed,
    int32_t*       C,
    int            M,
    int            K,
    int            N
);

// ── 获取 SVL ────────────────────────────────────────────────────
static inline int get_svl_bytes() {
    int svl = 0;
    // 读取向量长度，乘以 1 倍
    __asm__ volatile("rdsvl %0, #1" : "=r"(svl));
    return svl;
}

// =============================================================================
// 打包函数（与汇编内核严格对应）
// =============================================================================

// pack_A: [M][K] → [M/16][K/4][16][4]
// 内存顺序：i_tile → k_grp → ii → kk
// 每 64 字节 = 一次 ld1b z0 的数据
void pack_A(int M, int K, const int8_t* src, int8_t* dst) {
    assert(M % 16 == 0 && K % 4 == 0);
    const int num_m_tiles = M / 16;
    const int num_k_grps  = K / 4;
    int idx = 0;
    for (int i_tile = 0; i_tile < num_m_tiles; ++i_tile) {
        for (int k_grp = 0; k_grp < num_k_grps; ++k_grp) {
            for (int ii = 0; ii < 16; ++ii) {
                // A[i_tile*16 + ii][k_grp*4 : k_grp*4+4]
                const int row = i_tile * 16 + ii;
                const int col = k_grp * 4;
                dst[idx++] = src[row * K + col + 0];
                dst[idx++] = src[row * K + col + 1];
                dst[idx++] = src[row * K + col + 2];
                dst[idx++] = src[row * K + col + 3];
            }
        }
    }
}

// pack_B: B[K][N]（原始列主序矩阵，B_T[j][k] = B[k][j]）
//       → [N/16][K/4][16][4]
// 语义：B_T 的第 j_tile 行块，按 k_grp 分组
void pack_B(int K, int N, const int8_t* src, int8_t* dst) {
    assert(N % 16 == 0 && K % 4 == 0);
    const int num_n_tiles = N / 16;
    const int num_k_grps  = K / 4;
    int idx = 0;
    for (int j_tile = 0; j_tile < num_n_tiles; ++j_tile) {
        for (int k_grp = 0; k_grp < num_k_grps; ++k_grp) {
            for (int jj = 0; jj < 16; ++jj) {
                // B_T[j_tile*16 + jj][k_grp*4 : k_grp*4+4]
                // = B[k_grp*4 : k_grp*4+4][j_tile*16 + jj]
                const int j   = j_tile * 16 + jj;
                const int k   = k_grp * 4;
                // B 是 [K][N]，B[k][j] = src[k*N + j]
                dst[idx++] = src[(k+0) * N + j];
                dst[idx++] = src[(k+1) * N + j];
                dst[idx++] = src[(k+2) * N + j];
                dst[idx++] = src[(k+3) * N + j];
            }
        }
    }
}

// =============================================================================
// 参考实现（标量，A[M×K] × B[K×N]）
// 注意：B 的存储格式是 [K][N]（与 pack_B 输入一致）
// =============================================================================
void ref_gemm(int M, int K, int N, const int8_t* A, const int8_t* B, int32_t* C) {
    memset(C, 0, M * N * sizeof(int32_t));
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < N; ++j)
                C[i*N+j] += (int32_t)A[i*K+k] * (int32_t)B[k*N+j];
}

// =============================================================================
// 正确性测试
// =============================================================================
bool correctness_test(int M, int K, int N, bool verbose = false) {
    const size_t A_bytes = M * K;
    const size_t B_bytes = K * N;
    const size_t C_bytes = M * N * sizeof(int32_t);

    int8_t*  A_raw   = (int8_t*)aligned_alloc(64, A_bytes);
    int8_t*  B_raw   = (int8_t*)aligned_alloc(64, B_bytes);
    int8_t*  A_pack  = (int8_t*)aligned_alloc(64, A_bytes);
    int8_t*  B_pack  = (int8_t*)aligned_alloc(64, B_bytes);
    int32_t* C_ref   = (int32_t*)aligned_alloc(64, C_bytes);
    int32_t* C_sme   = (int32_t*)aligned_alloc(64, C_bytes);

    // 初始化
    srand(12345);
    for (int i = 0; i < M*K; ++i) A_raw[i] = (int8_t)((rand() % 11) - 5);
    for (int i = 0; i < K*N; ++i) B_raw[i] = (int8_t)((rand() % 11) - 5);
    memset(C_sme, 0, C_bytes);

    // 打包
    pack_A(M, K, A_raw, A_pack);
    pack_B(K, N, B_raw, B_pack);

    // 计算参考结果
    ref_gemm(M, K, N, A_raw, B_raw, C_ref);

    // 调用 SME 内核
    sme_int8_gemm_v2(A_pack, B_pack, C_sme, M, K, N);

    // 比较
    int errors = 0;
    for (int i = 0; i < M*N; ++i) {
        if (C_ref[i] != C_sme[i]) {
            if (verbose && errors < 8)
                printf("  MISMATCH [%d,%d]: ref=%d sme=%d\n",
                       i/N, i%N, C_ref[i], C_sme[i]);
            ++errors;
        }
    }

    free(A_raw); free(B_raw); free(A_pack); free(B_pack); free(C_ref); free(C_sme);
    return errors == 0;
}

// =============================================================================
// 性能测试
// =============================================================================
struct BenchResult {
    double ms_sme;
    double ms_ref;
    double gops_sme;
    double speedup;
};

BenchResult benchmark(int M, int K, int N) {
    const size_t A_bytes = M * K;
    const size_t B_bytes = K * N;
    const size_t C_bytes = M * N * sizeof(int32_t);

    int8_t*  A_raw  = (int8_t*)aligned_alloc(64, A_bytes);
    int8_t*  B_raw  = (int8_t*)aligned_alloc(64, B_bytes);
    int8_t*  A_pack = (int8_t*)aligned_alloc(64, A_bytes);
    int8_t*  B_pack = (int8_t*)aligned_alloc(64, B_bytes);
    int32_t* C_sme  = (int32_t*)aligned_alloc(64, C_bytes);
    int32_t* C_ref  = (int32_t*)aligned_alloc(64, C_bytes);

    srand(42);
    for (int i = 0; i < M*K; ++i) A_raw[i] = (int8_t)((rand() % 7) - 3);
    for (int i = 0; i < K*N; ++i) B_raw[i] = (int8_t)((rand() % 7) - 3);
    pack_A(M, K, A_raw, A_pack);
    pack_B(K, N, B_raw, B_pack);

    const int WARMUP = 5;
    const int ITERS  = 50;

    // SME Warmup
    for (int i = 0; i < WARMUP; ++i)
        sme_int8_gemm_v2(A_pack, B_pack, C_sme, M, K, N);

    // SME Bench
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i)
        sme_int8_gemm_v2(A_pack, B_pack, C_sme, M, K, N);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_sme = std::chrono::duration<double,std::milli>(t1-t0).count() / ITERS;

    // REF Warmup
    for (int i = 0; i < 2; ++i)
        ref_gemm(M, K, N, A_raw, B_raw, C_ref);

    // REF Bench（只跑5次，标量很慢）
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 5; ++i)
        ref_gemm(M, K, N, A_raw, B_raw, C_ref);
    auto t3 = std::chrono::high_resolution_clock::now();
    double ms_ref = std::chrono::duration<double,std::milli>(t3-t2).count() / 5;

    double ops    = 2.0 * M * N * K;  // multiply + add
    double gops   = ops / 1e9 / (ms_sme / 1000.0);

    free(A_raw); free(B_raw); free(A_pack); free(B_pack); free(C_sme); free(C_ref);

    return { ms_sme, ms_ref, gops, ms_ref / ms_sme };
}

// =============================================================================
// main
// =============================================================================
int main() {
    printf("============================================\n");
    printf("  SME v2 INT8 GEMM 验证 & 性能测试\n");
    printf("============================================\n\n");

    // ── 硬件信息 ────────────────────────────────────────────────
    int svl = get_svl_bytes();
    printf("[硬件] SVL = %d 字节 (%d bits)\n", svl, svl*8);
    printf("[硬件] ZA tile 大小 = %d × %d int32\n", svl/4, svl/4);
    printf("[硬件] 每次 smopa 处理 = %d×%d×4 = %d MACs\n\n",
           svl/4, svl/4, (svl/4)*(svl/4)*4);

    if (svl != 64) {
        printf("[警告] 本代码针对 SVL=64B (M4) 硬编码，当前 SVL=%d，行为未定义\n\n", svl);
    }

    // ── 正确性测试 ──────────────────────────────────────────────
    printf("── 正确性测试 ──\n");

    struct TestCase { int M, K, N; };
    TestCase cases[] = {
        {16,  16,  16},   // 最小 tile
        {16,  64,  16},   // 单行/列 tile，多 K
        {32,  64,  32},   // 2×2 tile
        {64,  64,  64},   // 标准测试
        {128, 256, 128},  // 中等规模
        {256, 256, 256},  // 完整 256×256
    };

    bool all_pass = true;
    for (auto& tc : cases) {
        bool ok = correctness_test(tc.M, tc.K, tc.N, /*verbose=*/true);
        printf("  [%s] M=%d K=%d N=%d\n",
               ok ? "PASS ✅" : "FAIL ❌", tc.M, tc.K, tc.N);
        all_pass &= ok;
    }

    if (!all_pass) {
        printf("\n[错误] 存在正确性问题，跳过性能测试\n");
        return 1;
    }

    // ── 性能测试 ────────────────────────────────────────────────
    printf("\n── 性能测试 ──\n");
    printf("%-20s %10s %10s %10s %10s\n",
           "规模", "SME(ms)", "标量(ms)", "GOPS", "加速比");
    printf("%-20s %10s %10s %10s %10s\n",
           "----", "-------", "------", "----", "------");

    struct BenchCase { int M, K, N; };
    BenchCase bcases[] = {
        {64,  64,  64},
        {128, 128, 128},
        {256, 256, 256},
        {512, 256, 512},
    };

    for (auto& bc : bcases) {
        // 跳过标量太慢的大矩阵
        if (bc.M >= 512) {
            // 只跑 SME
            const size_t A_bytes = bc.M * bc.K;
            const size_t B_bytes = bc.K * bc.N;
            int8_t*  A_p = (int8_t*)aligned_alloc(64, A_bytes);
            int8_t*  B_p = (int8_t*)aligned_alloc(64, B_bytes);
            int32_t* C   = (int32_t*)aligned_alloc(64, bc.M*bc.N*sizeof(int32_t));
            pack_A(bc.M, bc.K, A_p, A_p);  // 原地（数据随机即可）
            pack_B(bc.K, bc.N, B_p, B_p);
            for (int i=0;i<5;++i) sme_int8_gemm_v2(A_p,B_p,C,bc.M,bc.K,bc.N);
            auto t0=std::chrono::high_resolution_clock::now();
            for (int i=0;i<20;++i) sme_int8_gemm_v2(A_p,B_p,C,bc.M,bc.K,bc.N);
            auto t1=std::chrono::high_resolution_clock::now();
            double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/20;
            double gops=2.0*bc.M*bc.N*bc.K/1e9/(ms/1000.0);
            char label[32]; snprintf(label,sizeof(label),"%d×%d×%d",bc.M,bc.K,bc.N);
            printf("%-20s %10.3f %10s %10.2f %10s\n",
                   label, ms, "N/A", gops, "N/A");
            free(A_p); free(B_p); free(C);
            continue;
        }

        auto r = benchmark(bc.M, bc.K, bc.N);
        char label[32]; snprintf(label,sizeof(label),"%d×%d×%d",bc.M,bc.K,bc.N);
        printf("%-20s %10.3f %10.3f %10.2f %9.1f×\n",
               label, r.ms_sme, r.ms_ref, r.gops_sme, r.speedup);
    }

    // ── 与 OS II 集成提示 ────────────────────────────────────────
    printf("\n── OS II Part2 集成说明 ──\n");
    printf("  调用方式（每个模数 s 调用一次）：\n");
    printf("    pack_A(m, k, A8i[s], A_packed);\n");
    printf("    pack_B(k, n, B8i[s], B_packed);  // B8i[s] 以 [n×k] 存储\n");
    printf("    sme_int8_gemm_v2(A_packed, B_packed, C8i[s], m, k, n);\n");
    printf("  注意：B8i 在 OS II 中是 [n×k]（每行一个 filter），\n");
    printf("        pack_B 输入期望 B[K][N]（即转置），\n");
    printf("        若 OS II 中 B8i[s] 已是 [n×k] 布局，\n");
    printf("        则 pack_B 的 src 参数直接传 B8i[s] 即可。\n");

    return 0;
}