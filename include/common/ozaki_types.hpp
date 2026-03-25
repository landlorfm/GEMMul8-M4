#pragma once

#include <cstdint>

namespace oz2 {

// CUDA-compatible vector replacements (CPU / Metal host safe)

/*  
 * 定义 “双双”精度，替换 CUDA 可编译的 vector 类型
 */

struct double2 {
    double x;
    double y;
};

struct float2 {
    float x;
    float y;
};

struct int2 {
    int x;
    int y;
    // int32_t x;
    // int32_t y;
};



} // namespace oz2