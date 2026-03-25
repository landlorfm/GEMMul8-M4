#include <cstdint>
#include <cstddef>

#include <cstring>
#include <algorithm>

#include "../../include/common/table.hpp"

namespace oz2 {
namespace cpu {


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
        // table::MODULI_I数组已定义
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


// ----------------------------------------------------------

// =============================================================================
// Tile 专用版：将 C32i 结果转换回 C8i 平面
// =============================================================================
void conv32i_2_8i_cpu_tile(
    size_t moduli_idx,
    size_t num_elements,
    const int32_t* src32,
    int8_t* dst8
) {
    if (moduli_idx == 0) {
        // 模 256：直接截断。使用编译器向量化。
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < num_elements; ++i) {
            dst8[i] = static_cast<int8_t>(src32[i]);
        }
    } else {
        // 通用模数：使用 Barrett-like 约减
        const int32_t p = table::moduli_i[moduli_idx - 1].x;
        const int32_t invp = table::moduli_i[moduli_idx - 1].y;

        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < num_elements; ++i) {
            int32_t v = src32[i];
            
            // 约减核心逻辑
            v -= mulhi_emulated(v, invp) * p;
            
            // 边界调整（确保结果在 int8 范围内）
            if (v > 127) v -= p;
            if (v < -128) v += p;
            
            dst8[i] = static_cast<int8_t>(v);
        }
    }
}




} // namespace cpu
} // namespace oz2