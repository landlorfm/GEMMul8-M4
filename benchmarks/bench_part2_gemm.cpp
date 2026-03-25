// =============================================================================
// 使用说明：
// =============================================================================
// 
// 1. 在 bench_final.cpp 文件开头添加必要的头文件（如果还没有）：
//    #include "../include/sme/sme_gemm_os2.hpp"
//    #include "../include/neon/gemm_neon_int8.hpp"
//
// 2. 将下面的 bench_part2_gemm() 函数添加到其他测试函数后面
//
// 3. 在 main() 函数中调用：
//    bench_part2_gemm();
//
// =============================================================================

// // =============================================================================
// // 测试6：Part2 GEMM 后端性能对比（隔离测试）
// // =============================================================================
// static void bench_part2_gemm() {
//     printf("\n");
//     printf("══════════════════════════════════════════════════════════\n");
//     printf("  测试6：Part2 GEMM 后端性能对比（隔离测试）\n");
//     printf("══════════════════════════════════════════════════════════\n");
//     printf("  说明：先运行 Part1 量化，然后只测量 Part2 的 14 次 GEMM\n\n");

//     const unsigned S = 14;
    
//     printf("%-14s %12s %12s %12s %12s %10s\n",
//            "规模", "SCALAR", "NEON", "SME", "SME+preB", "最优加速");
//     printf("%-14s %12s %12s %12s %12s %10s\n",
//            "----", "------", "----", "---", "--------", "--------");

//     struct Case { size_t m, n, k; int wu, it; };
//     Case cases[] = {
//         {128,  128,  128,  5, 30},
//         {256,  256,  256,  3, 20},
//         {512,  512,  512,  2, 10},
//         {1024, 1024, 1024, 1,  5},
//         {2048, 2048, 2048, 1,  3},
//         {4096, 4096, 4096, 1,  2},
//     };

//     for (auto& c : cases) {
//         std::vector<double> A(c.m*c.k), B(c.k*c.n);
//         rand_matrix(A, -1.0, 1.0);
//         rand_matrix(B, -1.0, 1.0);

//         // ─── Step 1: 运行 Part1 得到量化数据 ───
//         const size_t sizeA8i = c.m * c.k;
//         const size_t sizeB8i = c.n * c.k;
//         const size_t sizeC8i = c.m * c.n;
//         std::vector<int8_t>  A8i(S * sizeA8i);
//         std::vector<int8_t>  B8i(S * sizeB8i);
//         std::vector<int16_t> sftA(c.m), sftB(c.n);
        
//         oz2::cpu::fast::scaling_fast_fp64_parallel(
//             oz2::CublasOperation::N, oz2::CublasOperation::N,
//             c.m, c.n, c.k, S,
//             A.data(), c.k, A8i.data(), c.k, sizeA8i, sftA.data(),
//             B.data(), c.n, B8i.data(), c.k, sizeB8i, sftB.data(),
//             S - 2, false, false);

//         // ─── Step 2: 准备 Part2 所需的缓冲区 ───
//         std::vector<int32_t> C32i(sizeC8i);
//         std::vector<int8_t>  C8i(S * sizeC8i);
//         std::vector<int8_t>  pack_A_buf(sizeA8i);
//         std::vector<int8_t>  pack_B_buf(sizeB8i);
//         std::vector<int8_t>  cached_B_packed(S * sizeB8i);
        
//         // 为 SME_PREPACK_B 预打包 B（只做一次）
//         oz2::cpu::sme::prepare_B_packed(S, c.n, c.k, B8i.data(), cached_B_packed.data());

//         // ─── Step 3: 定义 Part2 GEMM 循环的测试函数 ───
//         auto run_part2 = [&](GemmBackend backend, bool use_prepack) {
//             return bench([&]{
//                 // Part2 核心：对 S=14 个模数分别做 GEMM + conv
//                 for (size_t i = 0; i < S; ++i) {
//                     const int8_t* Ai = A8i.data() + i * sizeA8i;
//                     const int8_t* Bi = B8i.data() + i * sizeB8i;
//                     int8_t*       Ci = C8i.data() + i * sizeC8i;
                    
//                     std::fill(C32i.begin(), C32i.end(), int32_t(0));
                    
//                     switch (backend) {
//                     case GemmBackend::SCALAR:
//                         // 纯标量三重循环
//                         for (size_t r = 0; r < c.m; ++r) {
//                             const int8_t* ar = Ai + r * c.k;
//                             int32_t*      cr = C32i.data() + r * c.n;
//                             for (size_t col = 0; col < c.n; ++col) {
//                                 const int8_t* br = Bi + col * c.k;
//                                 int32_t acc = 0;
//                                 for (size_t t = 0; t < c.k; ++t) 
//                                     acc += (int32_t)ar[t] * (int32_t)br[t];
//                                 cr[col] = acc;
//                             }
//                         }
//                         break;
                    
//                     case GemmBackend::NEON:
//                         gemm_int8_neon(c.m, c.n, c.k, Ai, Bi, C32i.data());
//                         break;
                    
//                     case GemmBackend::SME:
//                         if (use_prepack) {
//                             // 使用预打包的 B
//                             oz2::cpu::sme::gemm_int8_os2_prepack(
//                                 c.m, c.n, c.k, Ai,
//                                 cached_B_packed.data() + i * sizeB8i,
//                                 C32i.data(), pack_A_buf.data());
//                         } else {
//                             // 每次临时打包
//                             oz2::cpu::sme::gemm_int8_os2(
//                                 c.m, c.n, c.k, Ai, Bi, C32i.data(),
//                                 pack_A_buf.data(), pack_B_buf.data());
//                         }
//                         break;
                    
//                     default:
//                         break;
//                     }
                    
//                     // conv: int32 -> int8
//                     conv32i_2_8i_cpu(i, sizeC8i, C32i.data(), Ci);
//                 }
//             }, c.wu, c.it);
//         };

//         // ─── Step 4: 测量各后端 ───
//         double ms_scalar = run_part2(GemmBackend::SCALAR, false);
//         double ms_neon   = run_part2(GemmBackend::NEON, false);
//         double ms_sme    = run_part2(GemmBackend::SME, false);
//         double ms_sme_pre = run_part2(GemmBackend::SME, true);

//         double best = std::min({ms_neon, ms_sme, ms_sme_pre});
//         double speedup = ms_scalar / best;

//         char label[24];
//         snprintf(label, sizeof(label), "%zux%zux%zu", c.m, c.n, c.k);
//         printf("%-14s %12.3f %12.3f %12.3f %12.3f %9.1f×\n",
//                label, ms_scalar, ms_neon, ms_sme, ms_sme_pre, speedup);
//     }
    
//     // ─── Step 5: 显示详细加速比 (1024×1024 参考) ───
// // ─── 在 main 函数中添加调用 ───
// int main() {
//     printf("══════════════════════════════════════════════════════════\n");
//     printf("  OS II 完整性能测试套件\n");
//     printf("  Apple M4 | SVL=%d bytes | 14模数\n", get_svl());
//     printf("══════════════════════════════════════════════════════════\n");

//     // test_correctness();     // 1. 正确性
//     // test_precision();       // 2. 精度 vs 模数
//     // bench_part1();          // 3. Part1 并行加速比
//     // bench_e2e();            // 4. 端到端全组合
//     // bench_part1_breakdown();// 5. Part1 内部拆解
//     bench_part2_gemm();        // 6. Part2 GEMM 后端对比 ← 新增

//     printf("\n══════ 测试完成 ══════\n\n");
//     return 0;
// }