#pragma once
#include <cstdint>

extern "C" {
    __attribute__((noinline))
    void sme_int8_gemm_256(const int8_t* A, const int8_t* B, int32_t* C) {
        asm volatile(
            "smstart sm\n"
            "smstart za\n"
            "ptrue p0.b\n"

            // x9: row_idx
            "mov x9, #0\n"
            "1:\n" // loop_row
                // x10: col_idx
                "mov x10, #0\n"
                "2:\n" // loop_col
                    "zero {za}\n"
                    
                    // x11: k_idx
                    "mov x11, #0\n"
                    "3:\n" // loop_k
                        // 计算 A[row][k] 地址: A + row*256 + k
                        "mov x12, #256\n"
                        "mul x13, x9, x12\n"
                        "add x13, x13, x11\n"
                        "add x13, %[A], x13\n"
                        "ld1rb {z0.b}, p0/z, [x13]\n"

                        // 计算 B[k][col] 地址: B + k*256 + col
                        "mul x14, x11, x12\n"
                        "add x14, x14, x10\n"
                        "add x14, %[B], x14\n"
                        "ld1b {z1.b}, p0/z, [x14]\n"

                       "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n"

                        "add x11, x11, #1\n"
                        "cmp x11, #256\n"
                        "b.ne 3b\n"

                    // 写回 ZA0 块
                    "mov w12, #0\n"
                    "4:\n" // store_za_block
                        // 计算 C[row + w12][col] 地址
                        "add x15, x9, x12\n" 
                        "mov x16, #1024\n"    // 256 * 4 bytes
                        "mul x15, x15, x16\n"
                        "mov x17, x10\n"
                        "lsl x17, x17, #2\n"  // col * 4
                        "add x15, x15, x17\n"
                        "add x15, %[C], x15\n"

                        // 严格使用你验证成功的 [w12, 0] 语法
                        "st1w {za0h.s[w12, 0]}, p0, [x15]\n"
                        
                        "add w12, w12, #1\n"
                        "cmp w12, #16\n" 
                        "b.ne 4b\n"

                    "add x10, x10, #64\n"
                    "cmp x10, #256\n"
                    "b.ne 2b\n"

                "add x9, x9, #64\n"
                "cmp x9, #256\n"
                "b.ne 1b\n"

            "smstop za\n"
            "smstop sm\n"
            :
            : [A] "r" (A), [B] "r" (B), [C] "r" (C)
            : "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "w12", "z0", "z1", "p0", "memory"
        );
    }
}