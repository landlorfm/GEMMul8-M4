.section __TEXT,__text,regular,pure_instructions
.p2align 4
.globl _sme_int8_gemm_16x16

_sme_int8_gemm_16x16:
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

    lsl     x28, x4, #4     // K * 16
    lsl     x19, x5, #2     // N * 4
    lsr     x26, x3, #4     // M / 16
    lsr     x27, x5, #4     // N / 16 (单 Tile 步进)

    mov     x11, x0         // A_base
    mov     x6,  #0 

.Lloop_m_16:
    mov     x16, x1         // B_base
    mov     x7,  #0 

.Lloop_n_16:
    mov     x9,  x11        // A_ptr
    mov     x10, x16        // B_ptr
    zero    {za}
    lsr     x8, x4, #2

.Lloop_k_16:
    ld1b    {z0.b}, p0/z, [x9]
    ld1b    {z1.b}, p0/z, [x10]
    smopa   za0.s, p0/m, p0/m, z0.b, z1.b
    add     x9,  x9,  #64
    add     x10, x10, #64
    subs    x8, x8, #1
    b.ne    .Lloop_k_16

.Lstore_16:
    lsl     x12, x6, #4
    mul     x15, x12, x19
    add     x15, x2, x15
    lsl     x12, x7, #6     // j * 16 * 4
    add     x15, x15, x12   // C_ptr
    mov     w12, #0
.Lstore_rows_16:
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    add     x15, x15, x19
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    .Lstore_rows_16

    add     x16, x16, x28
    add     x7,  x7,  #1
    cmp     x7,  x27
    b.lt    .Lloop_n_16

    add     x11, x11, x28
    add     x6,  x6,  #1
    cmp     x6,  x26
    b.lt    .Lloop_m_16

    smstop  za
    smstop  sm
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret




.section __TEXT,__text,regular,pure_instructions
.p2align 4
.globl _sme_int8_gemm_16x32

// 参数: x0=A_ptr, x1=B_ptr, x2=C_ptr, x3=M, x4=K, x5=N
_sme_int8_gemm_16x32:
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

    // 预计算常量
    lsl     x28, x4, #4     // Tile_A_Bytes = K * 16 (一个 16xK 的块)
    lsl     x19, x5, #2     // C_Row_Stride_Bytes = N * 4
    lsr     x26, x3, #4     // M_Tiles = M / 16
    lsr     x27, x5, #5     // N_Dual_Tiles = N / 32 (核心修改：步进为 32)

    mov     x11, x0         // x11 = A_base
    mov     x6,  #0         // i_tile loop

.Lloop_m_32:
    mov     x16, x1         // x16 = B_base (每次换行回到 B 起点)
    mov     x7,  #0         // j_dual_tile loop

.Lloop_n_32:
    mov     x9,  x11        // x9 = A_working_ptr
    mov     x10, x16        // x10 = B_left_ptr
    add     x17, x16, x28   // x17 = B_right_ptr (偏移一个 K*16 的 Tile)

    zero    {za}
    lsr     x8, x4, #2      // k_groups = K / 4 (smopa 每次消耗 4 个 k)
    mov     x18, #16        // 加载步进

.Lloop_k_32:
    // 1. 加载数据（不带后增量）
    ld1b    {z0.b}, p0/z, [x9]
    ld1b    {z1.b}, p0/z, [x10]
    ld1b    {z2.b}, p0/z, [x17]

    // 2. 执行计算
    smopa   za0.s, p0/m, p0/m, z0.b, z1.b
    smopa   za1.s, p0/m, p0/m, z0.b, z2.b

    // 3. 手动更新指针 (16 字节偏移)
    add     x9,  x9,  #64
    add     x10, x10, #64
    add     x17, x17, #64

    subs    x8, x8, #1
    b.ne    .Lloop_k_32

.Lstore_32:
    // 计算 C 的起始位置: C + (i*16)*N + (j*32)
    lsl     x12, x6, #4     // row_idx = i * 16
    mul     x15, x12, x19   // row_offset = row_idx * C_stride
    add     x15, x2, x15    // C_row_ptr
    lsl     x12, x7, #7     // col_offset = j * 32 * 4 (bytes)
    add     x15, x15, x12   // Final C_ptr (指向当前 16x32 块的左上角)
    
    add     x14, x15, #64   // x14 指向当前行右侧 16 列的起始位置 (16 elements * 4 bytes)

    mov     w12, #0

.Lstore_rows_32:
    st1w    {za0h.s[w12, 0]}, p1, [x15]    // 存左半部分 (ZA0)
    st1w    {za1h.s[w12, 0]}, p1, [x14]    // 存右半部分 (ZA1)
    
    add     x15, x15, x19   // x15 跳到下一行
    add     x14, x14, x19   // x14 跳到下一行
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    .Lstore_rows_32

    // 推进 B 指针：跳过两个已处理的 16-col Tile (共 32*K 字节)
    lsl     x12, x28, #1
    add     x16, x16, x12
    add     x7,  x7,  #1
    cmp     x7,  x27
    b.lt    .Lloop_n_32

    // 推进 A 指针
    add     x11, x11, x28
    add     x6,  x6,  #1
    cmp     x6,  x26
    b.lt    .Lloop_m_32

    smstop  za
    smstop  sm
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret





; .section __TEXT,__text,regular,pure_instructions
; .p2align 4
; .globl _sme_int8_gemm_16x64

; // 参数: x0=A_ptr, x1=B_ptr, x2=C_ptr, x3=M, x4=K, x5=N
; _sme_int8_gemm_16x64:
;     stp     x29, x30, [sp, #-96]!
;     mov     x29, sp
;     stp     x19, x20, [sp, #16]
;     stp     x21, x22, [sp, #32]
;     stp     x23, x24, [sp, #48]
;     stp     x25, x26, [sp, #64]
;     stp     x27, x28, [sp, #80]

;     smstart sm
;     smstart za

;     ptrue   p0.b
;     ptrue   p1.s

;     // 预计算常量
;     lsl     x28, x4, #4     // Tile_A_Bytes = K * 16 (16xK 块的大小)
;     lsl     x19, x5, #2     // C_Row_Stride_Bytes = N * 4
;     lsr     x26, x3, #4     // M_Tiles = M / 16
;     lsr     x27, x5, #6     // N_Quad_Tiles = N / 64 (核心：步进为 64)

;     mov     x11, x0         // x11 = A_base
;     mov     x6,  #0         // i_tile loop

; .Lloop_m_64:
;     mov     x16, x1         // x16 = B_base
;     mov     x7,  #0         // j_quad_tile loop

; .Lloop_n_64:
;     mov     x9,  x11        // A_ptr
;     mov     x10, x16        // B_ptr_0 (ZA0)
;     add     x17, x16, x28   // B_ptr_1 (ZA1) = B + K*16
;     lsl     x12, x28, #1
;     add     x20, x16, x12   // B_ptr_2 (ZA2) = B + K*32
;     add     x21, x20, x28   // B_ptr_3 (ZA3) = B + K*48

;     zero    {za}
;     lsr     x8, x4, #2      // k_groups = K / 4

; .Lloop_k_64:
;     ld1b    {z0.b}, p0/z, [x9]
;     ld1b    {z1.b}, p0/z, [x10]
;     ld1b    {z2.b}, p0/z, [x17]
;     ld1b    {z3.b}, p0/z, [x20]
;     ld1b    {z4.b}, p0/z, [x21]

;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b
;     smopa   za1.s, p0/m, p0/m, z0.b, z2.b
;     smopa   za2.s, p0/m, p0/m, z0.b, z3.b
;     smopa   za3.s, p0/m, p0/m, z0.b, z4.b

;     // 更新指针 (M4 VL = 64)
;     add     x9,  x9,  #64
;     add     x10, x10, #64
;     add     x17, x17, #64
;     add     x20, x20, #64
;     add     x21, x21, #64

;     subs    x8, x8, #1
;     b.ne    .Lloop_k_64



; .Lstore_64:
;     // 计算 C 指针位置
;     lsl     x12, x6, #4     // i * 16
;     mul     x15, x12, x19   // (i*16) * C_stride
;     add     x15, x2, x15    // C_base_row
;     lsl     x12, x7, #8     // j * 64 * 4 bytes = j * 256
;     add     x15, x15, x12   // Final C_ptr

;     add     x14, x15, #64   // ZA1 基址
;     add     x22, x15, #128  // ZA2 基址
;     add     x23, x15, #192  // ZA3 基址

;     mov     w12, #0
; .Lstore_rows_64:
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     st1w    {za1h.s[w12, 0]}, p1, [x14]
;     st1w    {za2h.s[w12, 0]}, p1, [x22]
;     st1w    {za3h.s[w12, 0]}, p1, [x23]
    
;     add     x15, x15, x19
;     add     x14, x14, x19
;     add     x22, x22, x19
;     add     x23, x23, x19
;     add     w12, w12, #1
;     cmp     w12, #16
;     b.ne    .Lstore_rows_64

;     // 推进 B 指针：跳过 4 个 16-col Tile (64*K 字节)
;     lsl     x12, x28, #2
;     add     x16, x16, x12
;     add     x7,  x7,  #1
;     cmp     x7,  x27
;     b.lt    .Lloop_n_64

;     // 推进 A 指针
;     add     x11, x11, x28
;     add     x6,  x6,  #1
;     cmp     x6,  x26
;     b.lt    .Lloop_m_64

;     smstop  za
;     smstop  sm
;     // ... (寄存器恢复并返回) ...
;     ldp     x27, x28, [sp, #80]
;     ldp     x25, x26, [sp, #64]
;     ldp     x23, x24, [sp, #48]
;     ldp     x21, x22, [sp, #32]
;     ldp     x19, x20, [sp, #16]
;     ldp     x29, x30, [sp], #96
;     ret



#------------------------------------------------------------------------------
;### 16x64 v2: 减少指针数量，利用寄存器计算 B 的 Tile 基址
; .section __TEXT,__text,regular,pure_instructions
; .p2align 4
; .globl _sme_int8_gemm_16x64

; _sme_int8_gemm_16x64:
;     // --- 寄存器保存 ---
;     stp     x29, x30, [sp, #-96]!
;     mov     x29, sp
;     stp     x19, x20, [sp, #16]
;     stp     x21, x22, [sp, #32]
;     stp     x23, x24, [sp, #48]
;     stp     x25, x26, [sp, #64]
;     stp     x27, x28, [sp, #80]

;     smstart sm
;     smstart za
;     ptrue   p0.b
;     ptrue   p1.s

;     lsl     x28, x4, #4     // x28 = K * 16 (单个 16-col Tile 的大小)
;     lsl     x19, x5, #2     // C_Stride = N * 4
;     lsr     x26, x3, #4     // M_Tiles
;     lsr     x27, x5, #6     // N_Quad_Tiles (N/64)

;     mov     x11, x0         // A_base
;     mov     x6,  #0         // i_loop

; .Lloop_m:
;     mov     x16, x1         // B_base
;     mov     x7,  #0         // j_loop

; .Lloop_n:
;     mov     x9,  x11        // A_ptr
;     mov     x10, x16        // B_ptr (只用一个指针控制 64 列)
    
;     // 计算 4 个 Tile 的起始偏移 (相对于 x10)
;     // Tile0: +0
;     // Tile1: +x28
;     // Tile2: +x28 * 2
;     // Tile3: +x28 * 3
;     lsl     x12, x28, #1    // 2 * K * 16
;     add     x20, x10, x12   // Tile 2 base
;     add     x21, x20, x28   // Tile 3 base
;     // Tile 1 base 使用 x10 + x28

;     zero    {za}
;     lsr     x8, x4, #2      // k_groups = K / 4

; .Lloop_k:
;     // 加载 A (16 行 x 4 K)
;     ld1b    {z0.b}, p0/z, [x9]
    
;     // 加载 B 的 4 个 Tile (每个都是 16 列 x 4 K)
;     ld1b    {z1.b}, p0/z, [x10]           // Tile 0
;     ld1b    {z2.b}, p0/z, [x10, x28]      // Tile 1 (利用寄存器偏移)
;     ld1b    {z3.b}, p0/z, [x20]           // Tile 2
;     ld1b    {z4.b}, p0/z, [x21]           // Tile 3

;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b
;     smopa   za1.s, p0/m, p0/m, z0.b, z2.b
;     smopa   za2.s, p0/m, p0/m, z0.b, z3.b
;     smopa   za3.s, p0/m, p0/m, z0.b, z4.b

;     // 指针步进：每次 smopa 消耗了 4 个 K
;     // 对应内存：16 行 * 4 字节 = 64 字节
;     add     x9,  x9,  #64
;     add     x10, x10, #64
;     add     x20, x20, #64
;     add     x21, x21, #64

;     subs    x8, x8, #1
;     b.ne    .Lloop_k

; .Lstore_64:
;     // --- 存储逻辑 ---
;     lsl     x12, x6, #4     
;     mul     x15, x12, x19   
;     add     x15, x2, x15    
;     lsl     x12, x7, #8     
;     add     x15, x15, x12   // C_ptr (ZA0 对应位置)

;     add     x14, x15, #64   // ZA1 (16列 * 4字节)
;     add     x22, x15, #128  // ZA2 (32列 * 4字节)
;     add     x23, x15, #192  // ZA3 (48列 * 4字节)

;     mov     w12, #0
; .Lstore_rows:
;     st1w    {za0h.s[w12, 0]}, p1, [x15]
;     st1w    {za1h.s[w12, 0]}, p1, [x14]
;     st1w    {za2h.s[w12, 0]}, p1, [x22]
;     st1w    {za3h.s[w12, 0]}, p1, [x23]
;     add     x15, x15, x19
;     add     x14, x14, x19
;     add     x22, x22, x19
;     add     x23, x23, x19
;     add     w12, w12, #1
;     cmp     w12, #16
;     b.ne    .Lstore_rows

;     // 推进到下一个 64 列块
;     lsl     x12, x28, #2    // 4 * K * 16
;     add     x16, x16, x12
;     add     x7,  x7,  #1
;     cmp     x7,  x27
;     b.lt    .Lloop_n

;     // 推进到下一个 16 行块
;     add     x11, x11, x28   // A 移动 K*16
;     add     x6,  x6,  #1
;     cmp     x6,  x26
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







.section __TEXT,__text,regular,pure_instructions
.p2align 4
.globl _sme_int8_gemm_16x64

_sme_int8_gemm_16x64:
    // 1. 寄存器保护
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

    // 2. 常量预计算
    lsl     x28, x4, #4     // K * 16 (Tile 步进)
    lsl     x19, x5, #2     // C_Stride = N * 4
    lsr     x26, x3, #4     // M_Tiles
    lsr     x27, x5, #6     // N_Quad_Tiles

    mov     x11, x0         // A_base
    mov     x6,  #0         // i_loop

.Lloop_m:
    mov     x16, x1         // B_base
    mov     x7,  #0         // j_loop

; .Lloop_n:
;     mov     x9,  x11        
;     mov     x10, x16        
    
;     // 计算 Tile 偏移 (循环内保持不变)
;     mov     x20, x28        
;     lsl     x21, x28, #1    
;     add     x22, x21, x28   

;     zero    {za}
;     lsr     x8, x4, #3      // k_groups = K / 8 (Unroll x2)
; .Lloop_k:
;     // --- 第一组 4-K 加载 (K_n) ---
;     ld1b    {z0.b}, p0/z, [x9]
;     ld1b    {z1.b}, p0/z, [x10]
;     ld1b    {z2.b}, p0/z, [x10, x20]
;     ld1b    {z3.b}, p0/z, [x10, x21]
;     ld1b    {z4.b}, p0/z, [x10, x22]

;     // --- 第二组 4-K 加载 (K_n+1) ---
;     // A 偏移 64 字节 (1个VL)
;     ld1b    {z5.b}, p0/z, [x9, #1, mul vl]
;     // B Tile0 偏移 64 字节
;     ld1b    {z6.b}, p0/z, [x10, #1, mul vl]
    
;     // B 其他 Tile 偏移 64 字节：
;     // 注意：ld1b [base, offset_reg] 这种格式不支持再加立即数偏移
;     // 我们必须先计算临时地址，或者利用 mul vl 语法
;     add     x12, x10, x20                  // Tile 1 基址
;     ld1b    {z16.b}, p0/z, [x12, #1, mul vl]
    
;     add     x12, x10, x21                  // Tile 2 基址
;     ld1b    {z17.b}, p0/z, [x12, #1, mul vl]
    
;     add     x12, x10, x22                  // Tile 3 基址
;     ld1b    {z18.b}, p0/z, [x12, #1, mul vl]

;     // --- 第一组计算 (K_n) ---
;     smopa   za0.s, p0/m, p0/m, z0.b, z1.b
;     smopa   za1.s, p0/m, p0/m, z0.b, z2.b
;     smopa   za2.s, p0/m, p0/m, z0.b, z3.b
;     smopa   za3.s, p0/m, p0/m, z0.b, z4.b

;     // --- 第二组计算 (K_n+1) ---
;     smopa   za0.s, p0/m, p0/m, z5.b, z6.b
;     smopa   za1.s, p0/m, p0/m, z5.b, z16.b
;     smopa   za2.s, p0/m, p0/m, z5.b, z17.b
;     smopa   za3.s, p0/m, p0/m, z5.b, z18.b

;     // 指针步进：每次循环处理了 8 个 K (128 字节)
;     add     x9,  x9,  #128
;     add     x10, x10, #128

;     subs    x8, x8, #1
;     b.ne    .Lloop_k


.Lloop_n:
    mov     x9,  x11        
    mov     x10, x16        
    
    // 预取下一个 64 列块的开头 (B 矩阵)
    // 假设一个块很大，提前预取 1024 字节后的数据
    prfm    pldl1keep, [x10, #1024]
    
    mov     x20, x28        
    lsl     x21, x28, #1    
    add     x22, x21, x28   

    zero    {za}
    lsr     x8, x4, #3      // k_groups = K / 8
.Lloop_k:
    // --- 预取 A 和 B 的后续 $K$ 块 ---
    // #256 字节大约是 4 组向量后的位置
    prfm    pldl1keep, [x9, #256]
    prfm    pldl1keep, [x10, #256]

    // --- 第一组 4-K 加载 (K_n) ---
    ld1b    {z0.b}, p0/z, [x9]
    ld1b    {z1.b}, p0/z, [x10]
    ld1b    {z2.b}, p0/z, [x10, x20]
    ld1b    {z3.b}, p0/z, [x10, x21]
    ld1b    {z4.b}, p0/z, [x10, x22]

    // --- 第二组 4-K 加载 (K_n+1) ---
    ld1b    {z5.b}, p0/z, [x9, #1, mul vl]
    ld1b    {z6.b}, p0/z, [x10, #1, mul vl]
    
    add     x12, x10, x20
    ld1b    {z16.b}, p0/z, [x12, #1, mul vl]
    add     x12, x10, x21
    ld1b    {z17.b}, p0/z, [x12, #1, mul vl]
    add     x12, x10, x22
    ld1b    {z18.b}, p0/z, [x12, #1, mul vl]

    // --- 计算部分保持不变 ---
    smopa   za0.s, p0/m, p0/m, z0.b, z1.b
    smopa   za1.s, p0/m, p0/m, z0.b, z2.b
    smopa   za2.s, p0/m, p0/m, z0.b, z3.b
    smopa   za3.s, p0/m, p0/m, z0.b, z4.b

    smopa   za0.s, p0/m, p0/m, z5.b, z6.b
    smopa   za1.s, p0/m, p0/m, z5.b, z16.b
    smopa   za2.s, p0/m, p0/m, z5.b, z17.b
    smopa   za3.s, p0/m, p0/m, z5.b, z18.b

    add     x9,  x9,  #128
    add     x10, x10, #128

    subs    x8, x8, #1
    b.ne    .Lloop_k


.Lstore_64:
    // 存储部分完全维持 v3 逻辑 (16x64)
    lsl     x12, x6, #4     
    mul     x15, x12, x19   
    add     x15, x2, x15    
    lsl     x12, x7, #8     
    add     x15, x15, x12   

    add     x14, x15, #64   
    add     x23, x15, #128  
    add     x24, x15, #192  

    mov     w12, #0
.Lstore_rows:
    st1w    {za0h.s[w12, 0]}, p1, [x15]
    st1w    {za1h.s[w12, 0]}, p1, [x14]
    st1w    {za2h.s[w12, 0]}, p1, [x23]
    st1w    {za3h.s[w12, 0]}, p1, [x24]
    add     x15, x15, x19
    add     x14, x14, x19
    add     x23, x23, x19
    add     x24, x24, x19
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    .Lstore_rows

    // 推进
    lsl     x12, x28, #2    
    add     x16, x16, x12
    add     x7,  x7,  #1
    cmp     x7,  x27
    b.lt    .Lloop_n

    add     x11, x11, x28
    add     x6,  x6,  #1
    cmp     x6,  x26
    b.lt    .Lloop_m

    // 清理返回
    smstop  za
    smstop  sm
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret


