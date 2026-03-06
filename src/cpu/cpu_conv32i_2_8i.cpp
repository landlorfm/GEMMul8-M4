#include <cstdint>
#include <cstddef>

#include <cstring>
#include <algorithm>

#include "../common/table.hpp"

namespace oz2 {
namespace cpu {

// /**
//  * @brief
//  *   Convert INT32 GEMM result to INT8 residue for one modulus.
//  *
//  *   Semantics:
//  *     C8i[j] = C32i[j] mod p[mod_idx]
//  *     where result is in [-128, 127] and mathematically exact.
//  *
//  *   This is the CPU reference of conv_32i_2_8i_real.
//  */
// void conv32i_2_8i_cpu(
//     size_t mod_idx,
//     size_t sizeC,
//     const int32_t* C32i,
//     int8_t* C8i
// ) {
//     // mod_idx == 0 is reserved for mod 256
//     if (mod_idx == 0) {
//         for (size_t i = 0; i < sizeC; ++i) {
//             // Equivalent to mod 256, keep lower 8 bits
//             // C++ cast preserves two's complement
//             C8i[i] = static_cast<int8_t>(C32i[i]);
//         }
//         return;
//     }

//     // Other moduli: use table
//     const int32_t p = static_cast<int32_t>(
//         oz2::table::moduli_i[mod_idx - 1].x
//     );

//     for (size_t i = 0; i < sizeC; ++i) {
//         int32_t v = C32i[i];

//         // Exact mathematical mod
//         int32_t r = v % p;
//         if (r < 0) r += p;

//         // Map to signed 8-bit range
//         // CUDA version guarantees |r| < 128
//         if (r > 127) r -= p;

//         C8i[i] = static_cast<int8_t>(r);
//     }
// }


//------------------------------
// 模拟CUDA的__mulhi指令
// 返回两个32位整数相乘的高32位
//------------------------------
inline int32_t mulhi_emulated(int32_t a, int32_t b) {
    // 使用64位中间结果确保精确模拟
    int64_t product = static_cast<int64_t>(a) * static_cast<int64_t>(b);
    return static_cast<int32_t>(product >> 32);  // 取高32位
}

//------------------------------
// 统一接口：32位整数转换为8位整数（取模）
//------------------------------
void conv32i_2_8i_cpu(
    size_t i,          // 模数索引
    size_t sizeC,        // 元素个数（以int32_t为单位）
    const int32_t *C32i, // 输入：int32_t数组
    int8_t *C8i          // 输出：int8_t数组
) {
    // sizeC是int32_t的个数，但我们按4个为一组处理
    // 因此实际处理的组数是sizeC / 4
    const size_t num_groups = sizeC / 4;
    
    if (i == 0) {
        // 情况1：模数为256（直接截断）
        for (size_t group_idx = 0; group_idx < num_groups; ++group_idx) {
            const size_t base_idx = group_idx * 4;
            
            // 直接截断到int8_t
            C8i[base_idx]     = static_cast<int8_t>(C32i[base_idx]);
            C8i[base_idx + 1] = static_cast<int8_t>(C32i[base_idx + 1]);
            C8i[base_idx + 2] = static_cast<int8_t>(C32i[base_idx + 2]);
            C8i[base_idx + 3] = static_cast<int8_t>(C32i[base_idx + 3]);
        }
    } else {
        // 情况2：通用模数
        // 假设table::MODULI_I数组已定义
        const int32_t p = table::moduli_i[i - 1].x;    // 模数p
        const int32_t invp = table::moduli_i[i - 1].y; // 逆元invp
        
        for (size_t group_idx = 0; group_idx < num_groups; ++group_idx) {
            const size_t base_idx = group_idx * 4;
            
            // 处理4个元素
            for (int offset = 0; offset < 4; ++offset) {
                int32_t value = C32i[base_idx + offset];
                
                // 使用mulhi进行取模约减
                value -= mulhi_emulated(value, invp) * p;
                
                // 调整到[-128, 127]范围内
                value -= (value > 127) * p;
                value += (value < -128) * p;
                
                // 转换为int8_t
                C8i[base_idx + offset] = static_cast<int8_t>(value);
            }
        }
    }
    
    // 如果sizeC不是4的倍数，处理剩余元素
    const size_t remaining = sizeC % 4;
    if (remaining > 0) {
        const size_t base_idx = num_groups * 4;
        
        if (i == 0) {
            // 直接截断
            for (size_t offset = 0; offset < remaining; ++offset) {
                C8i[base_idx + offset] = static_cast<int8_t>(C32i[base_idx + offset]);
            }
        } else {
            // 通用取模
            const int32_t p = table::moduli_i[i - 1].x;    // 模数p
            const int32_t invp = table::moduli_i[i - 1].y; // 逆元invp
            
            for (size_t offset = 0; offset < remaining; ++offset) {
                int32_t value = C32i[base_idx + offset];
                
                // 使用mulhi进行取模约减
                value -= mulhi_emulated(value, invp) * p;
                
                // 调整到[-128, 127]范围内
                value -= (value > 127) * p;
                value += (value < -128) * p;
                
                // 转换为int8_t
                C8i[base_idx + offset] = static_cast<int8_t>(value);
            }
        }
    }
}


} // namespace cpu
} // namespace oz2