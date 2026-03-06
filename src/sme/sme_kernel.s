; ; ; ; ; ; ; .section __TEXT,__text,regular,pure_instructions
; ; ; ; ; ; ; .p2align 2
; ; ; ; ; ; ; .globl _sme_int8_gemm_adaptive

; ; ; ; ; ; ; _sme_int8_gemm_adaptive:
; ; ; ; ; ; ;     // x0: A_ptr, x1: B_ptr, x2: C_ptr, x3: M, x4: N, x5: K
; ; ; ; ; ; ;     stp     x29, x30, [sp, #-16]!
; ; ; ; ; ; ;     mov     x29, sp

; ; ; ; ; ; ;     smstart sm
; ; ; ; ; ; ;     smstart za
    
; ; ; ; ; ; ;     ptrue   p0.b
; ; ; ; ; ; ;     // 获取当前硬件的 SVL 字节数 (M4 上通常是 64)
; ; ; ; ; ; ;     cntb    x12 
    
; ; ; ; ; ; ;     mov     x9, #0          // i = 0 (Row index)
; ; ; ; ; ; ; loop_m:
; ; ; ; ; ; ;     mov     x10, #0         // j = 0 (Column index)
; ; ; ; ; ; ; loop_n:
; ; ; ; ; ; ;     zero    {za}            // 清空整个 ZA 累加器矩阵
    
; ; ; ; ; ; ;     mov     x11, #0         // k = 0 (Depth index)
; ; ; ; ; ; ; loop_k:
; ; ; ; ; ; ;     // 计算 A[i][k] 的地址并加载
; ; ; ; ; ; ;     // A 是 Row-Major: addr = A + i*K + k
; ; ; ; ; ; ;     madd    x13, x9, x5, x11
; ; ; ; ; ; ;     add     x13, x0, x13
; ; ; ; ; ; ;     ld1rb   {z0.b}, p0/z, [x13]  // 广播单个 A[i][k] 到 z0

; ; ; ; ; ; ;     // 计算 B[k][j] 的地址并加载
; ; ; ; ; ; ;     // B 是 Row-Major: addr = B + k*N + j
; ; ; ; ; ; ;     madd    x14, x11, x4, x10
; ; ; ; ; ; ;     add     x14, x1, x14
; ; ; ; ; ; ;     ld1b    {z1.b}, p0/z, [x14]  // 加载一行的一部分到 z1

; ; ; ; ; ; ;     // 执行外积：za0 = za0 + z0 * z1
; ; ; ; ; ; ;     // 注意：这里我们使用 p0/m (全通)，且未对 z0 做掩码，
; ; ; ; ; ; ;     // 因为我们后续会通过循环结构和写回来处理 4-way 带来的倍数关系
; ; ; ; ; ; ;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b

; ; ; ; ; ; ;     add     x11, x11, #1
; ; ; ; ; ; ;     cmp     x11, x5         // k < K
; ; ; ; ; ; ;     b.ne    loop_k

; ; ; ; ; ; ;     // 将结果从 ZA0 写回到 C[i][j]
; ; ; ; ; ; ;     // C 地址: addr = C + (i*N + j)*4
; ; ; ; ; ; ;     madd    x15, x9, x4, x10
; ; ; ; ; ; ;     lsl     x15, x15, #2
; ; ; ; ; ; ;     add     x15, x2, x15
    
; ; ; ; ; ; ;     // M4 修正：使用 w13 显式指定存储第 0 行切片
; ; ; ; ; ; ;     mov     w13, #0
; ; ; ; ; ; ;     st1w    {za0h.s[w13, 0]}, p0, [x15]

; ; ; ; ; ; ;     // 更新列索引：步进值为 SVL/4 (因为存储的是 32-bit int32)
; ; ; ; ; ; ;     // 但为了逻辑简单，我们直接按加载的字节数步进
; ; ; ; ; ; ;     add     x10, x10, x12, lsr #2 // 步进 16 (如果是 64字节 SVL)
; ; ; ; ; ; ;     cmp     x10, x4
; ; ; ; ; ; ;     b.lt    loop_n

; ; ; ; ; ; ;     add     x9, x9, #1      // 步进 1 行
; ; ; ; ; ; ;     cmp     x9, x3
; ; ; ; ; ; ;     b.lt    loop_m

; ; ; ; ; ; ;     smstop  za
; ; ; ; ; ; ;     smstop  sm
; ; ; ; ; ; ;     ldp     x29, x30, [sp], #16
; ; ; ; ; ; ;     ret


; ; ; ; ; ; // sme_kernel_adaptive.s
; ; ; ; ; ; .section __TEXT,__text,regular,pure_instructions
; ; ; ; ; ; .p2align 2
; ; ; ; ; ; .globl _sme_int8_gemm_adaptive

; ; ; ; ; ; _sme_int8_gemm_adaptive:
; ; ; ; ; ;     // x0: A, x1: B, x2: C, x3: M, x4: K, x5: N
; ; ; ; ; ;     stp     x29, x30, [sp, #-16]!
; ; ; ; ; ;     mov     x29, sp

; ; ; ; ; ;     smstart sm
; ; ; ; ; ;     smstart za
    
; ; ; ; ; ;     ptrue   p0.b
; ; ; ; ; ;     // 获取硬件向量字节数 (M4 通常是 64)
; ; ; ; ; ;     cntb    x12 
    
; ; ; ; ; ;     // 准备掩码：只保留 32-bit 容器中的第一个字节
; ; ; ; ; ;     mov     w16, #255
; ; ; ; ; ;     dup     z2.s, w16       // z2 = [0x000000FF, 0x000000FF, ...]

; ; ; ; ; ;     mov     x9, #0          // i = 0
; ; ; ; ; ; loop_m:
; ; ; ; ; ;     mov     x10, #0         // j = 0
; ; ; ; ; ; loop_n:
; ; ; ; ; ;     zero    {za}            
    
; ; ; ; ; ;     mov     x11, #0         // k = 0
; ; ; ; ; ; loop_k:
; ; ; ; ; ;     // 加载 A[i][k] 并广播
; ; ; ; ; ;     madd    x13, x9, x4, x11
; ; ; ; ; ;     add     x13, x0, x13
; ; ; ; ; ;     ld1rb   {z0.b}, p0/z, [x13]

; ; ; ; ; ;     // --- 关键修正：强制 4-way 变 1-way ---
; ; ; ; ; ;     // 这样 smopa 内部计算变成: Ak*Bk + Ak*0 + Ak*0 + Ak*0
; ; ; ; ; ;     and     z0.d, z0.d, z2.d

; ; ; ; ; ;     // 加载 B[k][j...j+SVL-1]
; ; ; ; ; ;     madd    x14, x11, x5, x10
; ; ; ; ; ;     add     x14, x1, x14
; ; ; ; ; ;     ld1b    {z1.b}, p0/z, [x14] 

; ; ; ; ; ;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b

; ; ; ; ; ;     add     x11, x11, #1
; ; ; ; ; ;     cmp     x11, x4
; ; ; ; ; ;     b.ne    loop_k

; ; ; ; ; ;     // 写回 C[i][j...j+15]
; ; ; ; ; ;     // 地址 = C + (i*N + j) * 4
; ; ; ; ; ;     madd    x15, x9, x5, x10
; ; ; ; ; ;     lsl     x15, x15, #2
; ; ; ; ; ;     add     x15, x2, x15
    
; ; ; ; ; ;     mov     w13, #0
; ; ; ; ; ;     st1w    {za0h.s[w13, 0]}, p0, [x15]

; ; ; ; ; ;     // 步进列索引：一个 SVL 包含的 int32 元素数量 (M4: 64/4 = 16)
; ; ; ; ; ;     add     x10, x10, x12, lsr #2 
; ; ; ; ; ;     cmp     x10, x5
; ; ; ; ; ;     b.lt    loop_n

; ; ; ; ; ;     add     x9, x9, #1
; ; ; ; ; ;     cmp     x9, x3
; ; ; ; ; ;     b.lt    loop_m

; ; ; ; ; ;     smstop  za
; ; ; ; ; ;     smstop  sm
; ; ; ; ; ;     ldp     x29, x30, [sp], #16
; ; ; ; ; ;     ret


; ; ; ; ; // sme_kernel_fixed_reg.s
; ; ; ; ; .section __TEXT,__text,regular,pure_instructions
; ; ; ; ; .p2align 2
; ; ; ; ; .globl _sme_int8_gemm_adaptive

; ; ; ; ; _sme_int8_gemm_adaptive:
; ; ; ; ;     // x0: A, x1: B, x2: C, x3: M, x4: K, x5: N
; ; ; ; ;     stp     x29, x30, [sp, #-16]!
; ; ; ; ;     mov     x29, sp

; ; ; ; ;     smstart sm
; ; ; ; ;     smstart za
    
; ; ; ; ;     ptrue   p0.b
; ; ; ; ;     // 获取 SVL 对应的 32-bit 元素个数 (M4 通常是 16)
; ; ; ; ;     // 注意：我们将这个值存入 x20，避开传参寄存器 x0-x7 和索引寄存器 w12-w15
; ; ; ; ;     cntw    x20             
    
; ; ; ; ;     // 准备屏蔽掩码 (0xFF)，确保 1-way 累加
; ; ; ; ;     mov     w17, #255
; ; ; ; ;     dup     z2.s, w17

; ; ; ; ;     mov     x9, #0          // i = 0 (行循环)
; ; ; ; ; loop_m:
; ; ; ; ;     mov     x10, #0         // j = 0 (列循环)
; ; ; ; ; loop_n:
; ; ; ; ;     zero    {za}            // 每一组 1x16 结果开始前清空
    
; ; ; ; ;     mov     x11, #0         // k = 0 (K轴循环)
; ; ; ; ; loop_k:
; ; ; ; ;     // A[i][k] 地址计算
; ; ; ; ;     mul     x13, x9, x4
; ; ; ; ;     add     x13, x13, x11
; ; ; ; ;     add     x13, x0, x13
; ; ; ; ;     ld1rb   {z0.b}, p0/z, [x13]
; ; ; ; ;     and     z0.d, z0.d, z2.d    // 抹除 Ak 以外的通道

; ; ; ; ;     // B[k][j] 地址计算
; ; ; ; ;     mul     x14, x11, x5
; ; ; ; ;     add     x14, x14, x10
; ; ; ; ;     add     x14, x1, x14
; ; ; ; ;     ld1b    {z1.b}, p0/z, [x14] 

; ; ; ; ;     // 执行外积：结果稳定在 ZA0 的 Slice 0
; ; ; ; ;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b

; ; ; ; ;     add     x11, x11, #1
; ; ; ; ;     cmp     x11, x4
; ; ; ; ;     b.ne    loop_k

; ; ; ; ;     // --- 安全写回阶段 ---
; ; ; ; ;     // C 地址: (i * N + j) * 4 字节
; ; ; ; ;     mul     x15, x9, x5
; ; ; ; ;     add     x15, x15, x10
; ; ; ; ;     lsl     x15, x15, #2
; ; ; ; ;     add     x15, x2, x15
    
; ; ; ; ;     // 【关键修正】使用符合规范的 w12 寄存器，且在指令前立即清零
; ; ; ; ;     mov     w12, #0
; ; ; ; ;     st1w    {za0h.s[w12, 0]}, p0, [x15]

; ; ; ; ;     // 步进列：j += SVL_Width
; ; ; ; ;     add     x10, x10, x20
; ; ; ; ;     cmp     x10, x5
; ; ; ; ;     b.lt    loop_n

; ; ; ; ;     add     x9, x9, #1
; ; ; ; ;     cmp     x9, x3
; ; ; ; ;     b.lt    loop_m

; ; ; ; ;     smstop  za
; ; ; ; ;     smstop  sm
; ; ; ; ;     ldp     x29, x30, [sp], #16
; ; ; ; ;     ret


; ; ; ;DeepSeek
; ; ; ; .section __TEXT,__text,regular,pure_instructions
; ; ; ; .p2align 2
; ; ; ; .globl _sme_int8_gemm_basic

; ; ; ; _sme_int8_gemm_basic:
; ; ; ;     stp     x29, x30, [sp, #-16]!
; ; ; ;     mov     x29, sp

; ; ; ;     smstart sm
; ; ; ;     smstart za
    
; ; ; ;     ptrue   p0.b
; ; ; ;     cntw    x20

; ; ; ;     mov     x9, #0
; ; ; ; loop_m:
; ; ; ;     mov     x10, #0
; ; ; ; loop_n:
; ; ; ;     // 清零累加器
; ; ; ;     zero    {za}
    
; ; ; ;     mov     x11, #0
; ; ; ; loop_k:
; ; ; ;     // 加载 A[i][k]
; ; ; ;     mul     x13, x9, x4
; ; ; ;     add     x13, x13, x11
; ; ; ;     add     x13, x0, x13
; ; ; ;     ld1rb   {z0.b}, p0/z, [x13]

; ; ; ;     // 加载 B[k][j]
; ; ; ;     mul     x14, x11, x5
; ; ; ;     add     x14, x14, x10
; ; ; ;     add     x14, x1, x14
; ; ; ;     ld1b    {z1.b}, p0/z, [x14]

; ; ; ;     // 手动清零其他通道的简单方法
; ; ; ;     // 将 z0 的其他通道设为0
; ; ; ;     fmov    s0, s0              // 只保留第一个通道的值

; ; ; ;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b

; ; ; ;     add     x11, x11, #1
; ; ; ;     cmp     x11, x4
; ; ; ;     b.ne    loop_k

; ; ; ;     // 存储结果
; ; ; ;     mul     x15, x9, x5
; ; ; ;     add     x15, x15, x10
; ; ; ;     lsl     x15, x15, #2
; ; ; ;     add     x15, x2, x15
    
; ; ; ;     mov     w12, #0
; ; ; ;     st1w    {za0h.s[w12, 0]}, p0, [x15]

; ; ; ;     add     x10, x10, #1
; ; ; ;     cmp     x10, x5
; ; ; ;     b.lt    loop_n

; ; ; ;     add     x9, x9, #1
; ; ; ;     cmp     x9, x3
; ; ; ;     b.lt    loop_m

; ; ; ;     smstop  za
; ; ; ;     smstop  sm
; ; ; ;     ldp     x29, x30, [sp], #16
; ; ; ;     ret




; ; ; .section __TEXT,__text,regular,pure_instructions
; ; ; .p2align 2
; ; ; .globl _sme_int8_gemm_adaptive

; ; ; _sme_int8_gemm_adaptive:
; ; ;     // x0: A, x1: B, x2: C, x3: M, x4: K, x5: N
; ; ;     stp     x29, x30, [sp, #-32]!
; ; ;     stp     x19, x20, [sp, #16]
; ; ;     mov     x29, sp

; ; ;     smstart sm
; ; ;     smstart za
    
; ; ;     ptrue   p0.b
; ; ;     cntw    x20             // 获取当前架构的 SVL (以 int32 计，如 16)
    
; ; ;     mov     x9, #0          // i = 0
; ; ; loop_m:
; ; ;     mov     x10, #0         // j = 0
; ; ; loop_n:
; ; ;     zero    {za}            // 清空所有 ZA Tile
    
; ; ;     mov     x11, #0         // k = 0
; ; ; loop_k:
; ; ;     // --- 修正 A 矩阵加载 ---
; ; ;     // 计算绝对地址：x13 = x0 + (i * K + k)
; ; ;     mul     x13, x9, x4     // i * K
; ; ;     add     x13, x13, x11   // i * K + k
; ; ;     add     x13, x0, x13    // 关键：将基址 x0 加进去得到绝对地址
    
; ; ;     // 使用绝对地址寻址，不再带偏移寄存器
; ; ;     ld1rw   {z0.s}, p0/z, [x13]

; ; ;     // --- 修正 B 矩阵加载 ---
; ; ;     // 计算绝对地址：x14 = x1 + (j * K + k)
; ; ;     mul     x14, x10, x4    // j * K
; ; ;     add     x14, x14, x11   // j * K + k
; ; ;     add     x14, x1, x14    // 关键：将基址 x1 加进去
    
; ; ;     ld1b    {z1.b}, p0/z, [x14] 

; ; ;     // 执行有符号整数外积累加
; ; ;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b

; ; ;     ; mul     x13, x9, x4     // i * K
; ; ;     ; add     x13, x13, x11   // i * K + k
; ; ;     ; ld1rw   {z0.s}, p0/z, [x0, x13]

; ; ;     // --- 加载 B 矩阵 ---
; ; ;     // 根据 CPU 参考代码: B 是转置的，即 B[j][k]
; ; ;     // 但 smopa 需要 B 的向量 z1 与 A 的外积。
; ; ;     // 为了对齐 CPU 的 res[i][j] += A[i][k]*B[j][k]
; ; ;     // 我们加载 B[j...j+15][k...k+3]
; ; ;     // 这里假设 B 已经过重排（Packing），若没重排，性能会低。
; ; ;     // 简单起见，这里演示直接从内存读取
; ; ;     mul     x14, x10, x4    // j * K (注意这里用 K，因为 CPU 参考实现里 B 是 [N][K])
; ; ;     add     x14, x14, x11   // j * K + k
; ; ;     ld1b    {z1.b}, p0/z, [x1, x14] 

; ; ;     // 执行有符号整数外积累加
; ; ;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b

; ; ;     add     x11, x11, #4
; ; ;     cmp     x11, x4
; ; ;     b.lt    loop_k

; ; ;     // --- 写回 C[i][j...j+15] ---
; ; ;     // C 地址: C + (i * N + j) * 4
; ; ;     mul     x15, x9, x5     // i * N
; ; ;     add     x15, x15, x10   // i * N + j
; ; ;     lsl     x15, x15, #2    // offset in bytes
; ; ;     add     x15, x2, x15
    
; ; ;     // 将 ZA0 的第 0 行（切片）存回内存
; ; ;     // 注意：smopa 的结果分布在 ZA tile 中。因为我们只广播了 A 的一个 word，
; ; ;     // 结果就在 ZA0 的第 0 行切片中。
; ; ;     mov     w12, #0
; ; ;     st1w    {za0h.s[w12, 0]}, p0, [x15]

; ; ;     add     x10, x10, x20   // j += SVL_WIDE
; ; ;     cmp     x10, x5
; ; ;     b.lt    loop_n

; ; ;     add     x9, x9, #1      // i += 1
; ; ;     cmp     x9, x3
; ; ;     b.lt    loop_m

; ; ;     smstop  za
; ; ;     smstop  sm

; ; ;     ldp     x19, x20, [sp, #16]
; ; ;     ldp     x29, x30, [sp], #32
; ; ;     ret


; ; .section __TEXT,__text,regular,pure_instructions
; ; .p2align 2
; ; .globl _sme_int8_gemm_full

; ; _sme_int8_gemm_full:
; ;     // x0: A, x1: B_packed, x2: C, x3: M, x4: K, x5: N
; ;     stp     x29, x30, [sp, #-32]!
; ;     mov     x29, sp

; ;     smstart sm
; ;     smstart za
    
; ;     ptrue   p0.b
; ;     cntw    x20             // 每个 SVL 包含的 int32 数量 (例如 16)
    
; ;     mov     x9, #0          // i (Row index)
; ; loop_m:
; ;     mov     x10, #0         // j (Col index)
; ; loop_n:
; ;     zero    {za}            // 清空所有 Tile
    
; ;     // 计算 A 的行起始地址
; ;     mul     x11, x9, x4     // i * K
; ;     add     x12, x0, x11    // x12 = &A[i][0]
    
; ;     // 计算 B_packed 的块起始地址
; ;     // B_packed 布局: [N/SVL][K/4][SVL][4]
; ;     mul     x13, x10, x4    // j * K
; ;     add     x14, x1, x13    // x14 = &B_packed[j][0]

; ;     mov     x15, #0         // k_idx = 0
; ; loop_k:
; ;     // 加载 A 的 4 个元素并广播
; ;     // 注意：smopa 期望 A 向量在 K 维度是 4 字节块
; ;     ld1rw   {z0.s}, p0/z, [x12]
    
; ;     // 加载 B 的 SVL 宽度的向量 (包含 SVL 个 int8)
; ;     ld1b    {z1.b}, p0/z, [x14]

; ;     // 执行外积累加运算
; ;     // z0 (A) 的每个 32-bit 单元与 z1 (B) 做外积
; ;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b

; ;     add     x12, x12, #4    // A 指针移动 4 字节
; ;     add     x14, x14, x20, lsl #2 // B 指针移动 SVL 字节 (x20*4)
    
; ;     add     x15, x15, #4
; ;     cmp     x15, x4
; ;     b.lt    loop_k

; ;     // 将结果写回 C
; ;     // C 地址: &C[i][j]
; ;     mul     x16, x9, x5     // i * N
; ;     add     x16, x16, x10   // i * N + j
; ;     lsl     x16, x16, #2    // byte offset
; ;     add     x17, x2, x16
    
; ;     mov     w18, #0
; ;     st1w    {za0h.s[w12, 0]}, p0, [x17]

; ;     add     x10, x10, x20   // j += SVL_elements
; ;     cmp     x10, x5
; ;     b.lt    loop_n

; ;     add     x9, x9, #1
; ;     cmp     x9, x3
; ;     b.lt    loop_m

; ;     smstop  za
; ;     smstop  sm

; ;     ldp     x29, x30, [sp], #32
; ;     ret




; .section __TEXT,__text,regular,pure_instructions
; .p2align 4
; .globl _sme_int8_gemm

; // =============================================================================
; // sme_int8_gemm_v2 — INT8×INT8→INT32，SVL=64B (M4)
; //
; // void sme_int8_gemm_v2(
; //     const int8_t* A_packed,  // x0: [M/16][K/4][16][4]
; //     const int8_t* B_packed,  // x1: [N/16][K/4][16][4]
; //     int32_t*      C,         // x2: [M][N] 行主序
; //     int           M,         // x3
; //     int           K,         // x4
; //     int           N          // x5
; // )
; //
; // 寄存器分配（严格无冲突）：
; //   x20 = A_packed 基址
; //   x21 = B_packed 基址
; //   x22 = C 基址
; //   x23 = M
; //   x24 = K
; //   x25 = N
; //   x26 = M/16（行 tile 总数）
; //   x27 = N/16（列 tile 总数）
; //   x28 = tile_pack_bytes = K*16
; //   x19 = N*4（C 行字节跨步）
; //   x6  = i_tile（行 tile 循环变量）
; //   x7  = j_tile（列 tile 循环变量）
; //   x8  = k 循环计数（递减）
; //   x9  = A 当前指针（每 k_grp += 64B，每 j_tile 重置）
; //   x10 = B 当前指针（每 k_grp += 64B）
; //   x11 = A_tile_base（当前 i_tile 的 A 起始，j_tile 循环内恢复 x9 用）
; //   x13 = 临时（地址计算）
; //   x15 = C 写出指针（store 展开中步进）
; //   w12 = ZA 行索引（专用，只用于 st1w，范围 [w12,w15] 合法）
; //         注意：x12 绝不用于其他目的！
; // =============================================================================

; _sme_int8_gemm:
;     stp     x29, x30, [sp, #-96]!
;     mov     x29, sp
;     stp     x19, x20, [sp, #16]
;     stp     x21, x22, [sp, #32]
;     stp     x23, x24, [sp, #48]
;     stp     x25, x26, [sp, #64]
;     stp     x27, x28, [sp, #80]

;     // ── 进入流模式（整个函数期间保持）────────────────────────
;     smstart sm
;     smstart za

;     // ── 全真 Predicate ────────────────────────────────────────
;     ptrue   p0.b        // 64B 全真（ld1b + smopa）
;     ptrue   p1.s        // 16×4B 全真（st1w）

;     // ── 保存参数 & 预计算常量 ──────────────────────────────────
;     mov     x20, x0         // A_packed 基址
;     mov     x21, x1         // B_packed 基址
;     mov     x22, x2         // C 基址
;     mov     x23, x3         // M
;     mov     x24, x4         // K
;     mov     x25, x5         // N

;     lsl     x28, x24, #4    // tile_pack_bytes = K * 16
;     lsl     x19, x25, #2    // C 行字节跨步 = N * 4
;     lsr     x26, x23, #4    // 行 tile 总数 = M/16
;     lsr     x27, x25, #4    // 列 tile 总数 = N/16

;     // ── 行 tile 循环 ──────────────────────────────────────────
;     mov     x6, #0
; .Lloop_m:
;     // 计算当前 i_tile 的 A 打包数据起始地址，保存到 x11
;     // A_tile_base = A_packed + i_tile * tile_pack_bytes
;     mul     x11, x6, x28
;     add     x11, x20, x11   // x11 = &pack_A[i_tile][0]

;     // ── 列 tile 循环 ──────────────────────────────────────────
;     mov     x7, #0
; .Lloop_n:
;     // 每个 j_tile 开始时，从 A_tile_base 重置 x9
;     // Bug2 修正：x9 必须在此处重置，而不是在 .Lloop_m 只算一次
;     mov     x9, x11         // x9 = A_tile_base（每个 j_tile 都从头读 A）

;     // B_tile_base = B_packed + j_tile * tile_pack_bytes
;     mul     x13, x7, x28
;     add     x10, x21, x13   // x10 = &pack_B[j_tile][0]

;     // 清零 ZA（每个输出 tile 一次）
;     zero    {za}

;     // ── K 循环：K/4 次 smopa ──────────────────────────────────
;     lsr     x8, x24, #2     // x8 = K/4（循环次数）
; .Lloop_k:
;     ld1b    {z0.b}, p0/z, [x9]
;     ld1b    {z1.b}, p0/z, [x10]
;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b
;     add     x9,  x9,  #64
;     add     x10, x10, #64
;     subs    x8,  x8,  #1
;     b.ne    .Lloop_k

;     // ── Store za0.s → C[i_tile*16 : +16][j_tile*16 : +16] ────
;     //
;     // C 首行地址：x15 = C_base + i_tile*16*(N*4) + j_tile*16*4
;     //
;     // i_tile*16*(N*4) = x6 * 16 * x19
;     lsl     x13, x6, #4         // x6 * 16
;     mul     x15, x13, x19       // x6 * 16 * (N*4)
;     add     x15, x22, x15       // &C[i_tile*16][0]
;     lsl     x13, x7, #6         // j_tile * 64 = j_tile * 16 * 4
;     add     x15, x15, x13       // &C[i_tile*16][j_tile*16]

;     // !! Bug1 修正 !!
;     // w12 专用于 ZA 行索引（硬件要求 [w12,w15]）
;     // x15 专用于 C 写出地址
;     // 两者完全独立，add x15,... 不会影响 w12
;     mov     w12, #0
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     add     x15, x15, x19
;     add     w12, w12, #1
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     // 行 15 写完，不再需要步进

;     // ── j_tile 推进 ───────────────────────────────────────────
;     add     x7, x7, #1
;     cmp     x7, x27
;     b.lt    .Lloop_n

;     // ── i_tile 推进 ───────────────────────────────────────────
;     add     x6, x6, #1
;     cmp     x6, x26
;     b.lt    .Lloop_m

;     smstop  za
;     smstop  sm

;     ldp     x27, x28, [sp, #80]
;     ldp     x25, x26, [sp, #64]
;     ldp     x23, x24, [sp, #48]
;     ldp     x21, x22, [sp, #32]
;     ldp     x19, x20, [sp, #16]
;     ldp     x29, x30, [sp], #96
;     ret


// =============================================================================
// sme_gemm_v3.s — SME INT8 GEMM 汇编 v3（循环展开 + 指针递增）
// =============================================================================
//
// 相比 v2 的改进：
//
// 改进1：K 循环 4× 展开
//   原始：每次 smopa + 2×add + subs + bne = 5 条指令/次
//   展开后：4×smopa + 8×add + subs + bne = 14 条指令/4次
//   好处：减少分支预测压力，暴露 smopa 间的指令级并行
//   注意：K 必须是 16 的倍数（4×4=16字节）；对 K%16≠0 的尾部单独处理
//
// 改进2：j_tile 循环用指针递增替代 mul
//   原始：每次 j_tile 都 mul x13, x7, x28（乘法延迟3-5周期）
//   改进：x10_base 在 j_tile 循环外初始化，循环内直接 add x10_base, x28
//
// 改进3：A tile 地址也用递增
//   i_tile 循环：x11 += x28（每次迭代递增，消除 mul）
//
// 接口与 v2 完全相同，可直接替换链接
//
// =============================================================================

.section __TEXT,__text,regular,pure_instructions
.p2align 4
.globl _sme_int8_gemm   // 保持符号名与 v2 相同，直接替换

// 寄存器分配（与 v2 相同，新增 x16 用于展开临时）：
//   x20 = A_packed 基址
//   x21 = B_packed 基址
//   x22 = C 基址
//   x23 = M
//   x24 = K
//   x25 = N
//   x26 = M/16
//   x27 = N/16
//   x28 = tile_pack_bytes = K*16
//   x19 = N*4（C 行字节跨步）
//   x6  = i_tile
//   x7  = j_tile
//   x8  = k 循环计数
//   x9  = A 当前读指针
//   x10 = B 当前读指针
//   x11 = 当前 i_tile 的 A_tile_base（j_tile 循环恢复 x9 用）
//   x13 = 临时
//   x15 = C 写出指针
//   w12 = ZA 行索引（专用，[w12,w15] 合法范围）
//   x16 = B_tile_base（j_tile 循环用指针递增）

_sme_int8_gemm:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    smstart sm
    smstart za

    ptrue   p0.b
    ptrue   p1.s

    // 保存参数
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    mov     x23, x3
    mov     x24, x4
    mov     x25, x5

    // 预计算常量
    lsl     x28, x24, #4    // tile_pack_bytes = K * 16
    lsl     x19, x25, #2    // C 行字节跨步 = N * 4
    lsr     x26, x23, #4    // M/16
    lsr     x27, x25, #4    // N/16

    // ── 行 tile 循环 ──────────────────────────────────────────
    // 改进：x11 从 A_packed 基址开始，每 i_tile 递增 x28
    mov     x11, x20        // x11 = A_tile_base（初始 = A_packed）
    mov     x6,  #0

.Lloop_m_v3:
    // x16 = B_tile_base（初始 = B_packed，每 j_tile 递增 x28）
    mov     x16, x21
    mov     x7,  #0

.Lloop_n_v3:
    // x9 从当前 A tile 起始恢复
    mov     x9,  x11
    // x10 从当前 B tile 起始
    mov     x10, x16

    zero    {za}

    // ── K 循环（4× 展开）─────────────────────────────────────
    // x8 = K/16（展开因子4 × 基本步长4 = 16字节/次）
    // 前提：K 是 16 的倍数
    lsr     x8, x24, #4     // K / 16

.Lloop_k_v3:
    // 展开 1/4
    ld1b    {z0.b}, p0/z, [x9]
    ld1b    {z1.b}, p0/z, [x10]
    smopa   za0.s, p0/m, p0/m, z0.b, z1.b
    add     x9,  x9,  #64
    add     x10, x10, #64

    // 展开 2/4
    ld1b    {z2.b}, p0/z, [x9]
    ld1b    {z3.b}, p0/z, [x10]
    smopa   za0.s, p0/m, p0/m, z2.b, z3.b
    add     x9,  x9,  #64
    add     x10, x10, #64

    // 展开 3/4
    ld1b    {z4.b}, p0/z, [x9]
    ld1b    {z5.b}, p0/z, [x10]
    smopa   za0.s, p0/m, p0/m, z4.b, z5.b
    add     x9,  x9,  #64
    add     x10, x10, #64

    // 展开 4/4
    ld1b    {z6.b}, p0/z, [x9]
    ld1b    {z7.b}, p0/z, [x10]
    smopa   za0.s, p0/m, p0/m, z6.b, z7.b
    add     x9,  x9,  #64
    add     x10, x10, #64

    subs    x8,  x8,  #1
    b.ne    .Lloop_k_v3

    // ── K 尾部处理（K % 16 != 0 时）─────────────────────────
    // 计算尾部 k_grp 数：(K % 16) / 4
    and     x8, x24, #12    // K & 12（0, 4, 8, 12 四种可能）
    cbz     x8, .Lstore_v3  // 无尾部
    lsr     x8, x8, #2      // 转换为 smopa 次数（1,2,3）

.Ltail_k_v3:
    ld1b    {z0.b}, p0/z, [x9]
    ld1b    {z1.b}, p0/z, [x10]
    smopa   za0.s, p0/m, p0/m, z0.b, z1.b
    add     x9,  x9,  #64
    add     x10, x10, #64
    subs    x8,  x8,  #1
    b.ne    .Ltail_k_v3

.Lstore_v3:
    // ── Store za0.s → C ───────────────────────────────────────
    // x15 = &C[i_tile*16][j_tile*16]
    lsl     x13, x6, #4
    mul     x15, x13, x19
    add     x15, x22, x15
    lsl     x13, x7, #6
    add     x15, x15, x13

    mov     w12, #0
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    st1w    {za0h.s[w12, 0]}, p1, [x15]

    // ── j_tile 推进（指针递增，消除 mul）─────────────────────
    add     x16, x16, x28   // B_tile_base += tile_pack_bytes
    add     x7,  x7,  #1
    cmp     x7,  x27
    b.lt    .Lloop_n_v3

    // ── i_tile 推进（指针递增，消除 mul）─────────────────────
    add     x11, x11, x28   // A_tile_base += tile_pack_bytes
    add     x6,  x6,  #1
    cmp     x6,  x26
    b.lt    .Lloop_m_v3

    smstop  za
    smstop  sm

    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret