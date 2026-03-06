// #include <cmath>
// #include <cfenv>
// #include <cstdint>
// #include <algorithm>
// #include <limits>
// #include <bit>

// //==============================================================================
// // 辅助函数：模拟 CUDA 的 Tilogb
// //==============================================================================
// static inline int Tilogb_double(double in) {
//     return (in == 0.0) ? 0 : std::ilogb(in);
// }

// static inline int Tilogb_float(float in) {
//     return (in == 0.0f) ? 0 : std::ilogb(in);
// }

// //==============================================================================
// // 舍入模式控制 (RAII 风格)
// //==============================================================================
// class RoundingModeGuard {
//     int old_mode;
// public:
//     explicit RoundingModeGuard(int new_mode) {
//         old_mode = std::fegetround();
//         std::fesetround(new_mode);
//     }
//     ~RoundingModeGuard() {
//         std::fesetround(old_mode);
//     }
// };

// //==============================================================================
// // 模拟 CUDA 的舍入函数
// //==============================================================================

// // __double2float_ru: double → float (向上舍入)
// static inline float double2float_ru(double x) {
//     RoundingModeGuard guard(FE_UPWARD);
//     volatile double vx = x;  // 防止编译器优化
//     return static_cast<float>(vx);
// }

// // __fadd_ru: 向上舍入的加法
// static inline float fadd_ru(float a, float b) {
//     RoundingModeGuard guard(FE_UPWARD);
//     volatile float va = a, vb = b;  // 防止编译器优化
//     return va + vb;
// }

// // __fmaf_rd: 向下舍入的 FMA (fused multiply-add)
// static inline float fmaf_rd(float a, float b, float c) {
//     RoundingModeGuard guard(FE_DOWNWARD);
//     volatile float va = a, vb = b, vc = c;  // 防止编译器优化
//     return std::fma(va, vb, vc);
// }

// // __float2int_rd: 向下舍入转整数 (即 floor)
// static inline int float2int_rd(float x) {
//     return static_cast<int>(std::floor(x));
// }

// // __log2f: 标准 log2f (使用默认舍入)
// static inline float log2f_cpu(float x) {
//     return std::log2f(x);
// }

// //==============================================================================
// // CUDA 魔数：精确解析十六进制浮点字面量
// //==============================================================================
// // CUDA 原始字面量: 0x1.0000060000000p-1F
// //
// // 十六进制浮点字面量格式: 0xH.HHHHHHpE
// // - 0x1.000006 表示: 1 + 0x000006/0x1000000
// // - 0x000006 = 6 (十进制)
// // - 0x1000000 = 16^6 = 16777216 (十进制)
// // - 所以尾数 = 1 + 6/16777216 = 1.00000035762786865234375
// // - p-1 表示二进制指数 -1，即乘以 2^(-1) = 0.5
// // - 最终值 = 1.00000035762786865234375 * 0.5 = 0.500000178813934326171875
// //
// // IEEE 754 单精度位模式:
// // 符号 = 0
// // 指数 = 126 (127 - 1, 偏置后表示 2^-1)
// // 尾数 = 000000000000000000000011 (23位)
// //        = 0x000003 (十六进制)
// //
// // 完整位模式: 0 01111110 00000000000000000000011
// //           = 0x3F000003

// static inline constexpr float get_cuda_half_magic() {
//     // 直接使用 C++ 十六进制浮点字面量
//     // 注意：CUDA 的 0x1.0000060p-1F 后面多了个0，但对 float 精度无影响
//     return 0x1.000006p-1f;
// }

// constexpr float CUDA_HALF_MAGIC = get_cuda_half_magic();

// //==============================================================================
// // 完全匹配 CUDA 的 compute_sft<double> 实现
// //==============================================================================
// static inline int16_t compute_sft_fp64_exact(
//     double amax,
//     double vecnrm,
//     float log2P
// ) {
//     // 特殊情况处理
//     if (vecnrm == 0.0) {
//         // 当 vecnrm = 0 时，CUDA 中 log2f 会返回 -inf
//         // 导致 sft2 变得很大，最终被 cap 限制
//         // 这里模拟 CUDA 的行为
//         const int sft_cap = float2int_rd(log2P - 1.0f);
//         return static_cast<int16_t>(sft_cap - Tilogb_double(amax));
//     }
    
//     // 步骤 1: 获取 vecnrm 的二进制指数
//     const int exponent = Tilogb_double(vecnrm);
    
//     // 步骤 2: 将 vecnrm 归一化到 [1.0, 2.0) 范围
//     const double normalized = std::scalbn(vecnrm, -exponent);
    
//     // 步骤 3: double → float (向上舍入)
//     const float vecnrmf = double2float_ru(normalized);
    
//     // 步骤 4: log2(vecnrmf) + exponent (加法向上舍入)
//     const float log2vnrm = fadd_ru(log2f_cpu(vecnrmf), static_cast<float>(exponent));
    
//     // 步骤 5: FMA 计算 -CUDA_HALF_MAGIC * log2vnrm + log2P (向下舍入)
//     const float tmp = fmaf_rd(-CUDA_HALF_MAGIC, log2vnrm, log2P);
    
//     // 步骤 6: floor(tmp)
//     const int sft2 = float2int_rd(tmp);
    
//     // 步骤 7: min(floor(log2P - 1.0), sft2)
//     const int sft_cap = float2int_rd(log2P - 1.0f);
//     const int sft_tmp = std::min(sft_cap, sft2);
    
//     // 步骤 8: 减去 amax 的指数
//     return static_cast<int16_t>(sft_tmp - Tilogb_double(amax));
// }

// //==============================================================================
// // 完全匹配 CUDA 的 compute_sft<float> 实现
// //==============================================================================
// static inline int16_t compute_sft_fp32_cuda_exact(
//     float amax,
//     float vecnrm,
//     float log2P
// ) {
//     // 特殊情况处理
//     if (vecnrm == 0.0f) {
//         const int sft_cap = float2int_rd(log2P - 1.0f);
//         return static_cast<int16_t>(sft_cap - Tilogb_float(amax));
//     }
    
//     // 步骤 1: 直接计算 log2(vecnrm)
//     const float log2vnrm = log2f_cpu(vecnrm);
    
//     // 步骤 2: FMA 计算 -CUDA_HALF_MAGIC * log2vnrm + log2P (向下舍入)
//     const float tmp = fmaf_rd(-CUDA_HALF_MAGIC, log2vnrm, log2P);
    
//     // 步骤 3: floor(tmp)
//     const int sft2 = float2int_rd(tmp);
    
//     // 步骤 4: min(floor(log2P - 1.0), sft2)
//     const int sft_cap = float2int_rd(log2P - 1.0f);
//     const int sft_tmp = std::min(sft_cap, sft2);
    
//     // 步骤 5: 减去 amax 的指数
//     return static_cast<int16_t>(sft_tmp - Tilogb_float(amax));
// }

// //==============================================================================
// // 测试代码
// //==============================================================================
// #include <iostream>
// #include <iomanip>
// #include <cstring>

// // 用于查看浮点数的二进制表示
// void print_float_bits(float f) {
//     uint32_t bits = std::__bit_cast<uint32_t>(f);
//     std::cout << "0x" << std::hex << std::setfill('0') << std::setw(8) << bits << std::dec;
// }

// void test_magic_constant() {
//     std::cout << "=== CUDA Magic Constant ===\n";
//     std::cout << std::setprecision(20);
//     std::cout << "CUDA literal: 0x1.0000060000000p-1F (float precision: 0x1.000006p-1f)\n";
//     std::cout << "CUDA_HALF_MAGIC          = " << CUDA_HALF_MAGIC << "\n";
//     std::cout << "Exact 0.5                = " << 0.5f << "\n";
//     std::cout << "Difference               = " << (CUDA_HALF_MAGIC - 0.5f) << "\n";
//     std::cout << "Expected (1+3/2^23)/2    = " << ((1.0 + 3.0 / (1 << 23)) / 2.0) << "\n";
//     std::cout << "Bits: ";
//     print_float_bits(CUDA_HALF_MAGIC);
//     std::cout << " (expected: 0x3f000003)\n";
    
//     // 验证构造
//     uint32_t expected_bits = 0x3F000003u;
//     float from_bits = std::__bit_cast<float>(expected_bits);
//     std::cout << "From bits 0x3f000003     = " << from_bits << "\n";
//     std::cout << "Match: " << (CUDA_HALF_MAGIC == from_bits ? "YES ✓" : "NO ✗") << "\n\n";
// }

// void test_rounding_functions() {
//     std::cout << "=== Testing Rounding Functions ===\n\n";
    
//     // 测试 1: double2float_ru - 使用更敏感的测试值
//     double d1 = 1.00000005960464477539;  // 刚好在两个 float 值之间
//     float f1_ru = double2float_ru(d1);
    
//     // 临时改变舍入模式测试
//     {
//         RoundingModeGuard guard(FE_DOWNWARD);
//         volatile double vd1 = d1;
//         float f1_rd = static_cast<float>(vd1);
        
//         std::cout << "double2float test (value between two floats):\n";
//         std::cout << "  Input (double): " << std::setprecision(20) << d1 << "\n";
//         std::cout << "  Round-up:       " << std::setprecision(9) << f1_ru << " = ";
//         print_float_bits(f1_ru);
//         std::cout << "\n  Round-down:     " << f1_rd << " = ";
//         print_float_bits(f1_rd);
//         std::cout << "\n  Difference:     " << (f1_ru != f1_rd ? "DIFFERENT ✓" : "SAME ✗") << "\n\n";
//     }
    
//     // 测试 2: fadd_ru - 使用会产生舍入的加法
//     float a = 1.0f;
//     float b = std::ldexp(1.0f, -24);  // 2^-24, 刚好小于 float 最小 ULP
    
//     std::cout << "fadd test (a + b where b < ULP(a)):\n";
//     std::cout << "  a = " << a << ", b = " << std::setprecision(9) << b << "\n";
    
//     float sum_ru, sum_rd;
//     {
//         RoundingModeGuard guard(FE_UPWARD);
//         volatile float va = a, vb = b;
//         sum_ru = va + vb;
//     }
//     {
//         RoundingModeGuard guard(FE_DOWNWARD);
//         volatile float va = a, vb = b;
//         sum_rd = va + vb;
//     }
    
//     std::cout << "  Round-up:   " << sum_ru << " = ";
//     print_float_bits(sum_ru);
//     std::cout << "\n  Round-down: " << sum_rd << " = ";
//     print_float_bits(sum_rd);
//     std::cout << "\n  Difference: " << (sum_ru != sum_rd ? "DIFFERENT ✓" : "SAME ✗") << "\n\n";
    
//     // 测试 3: fmaf_rd - 使用会产生舍入的 FMA
//     float x = 1.0f / 3.0f;  // 0.333...
//     float y = 3.0f;
//     float z = -1.0f;
    
//     std::cout << "fmaf test (1/3 * 3 - 1, should be exactly 0 but has rounding):\n";
//     std::cout << "  x = " << std::setprecision(9) << x << " (1/3)\n";
//     std::cout << "  fma(x, 3, -1):\n";
    
//     float fma_rd, fma_ru;
//     {
//         RoundingModeGuard guard(FE_DOWNWARD);
//         volatile float vx = x, vy = y, vz = z;
//         fma_rd = std::fma(vx, vy, vz);
//     }
//     {
//         RoundingModeGuard guard(FE_UPWARD);
//         volatile float vx = x, vy = y, vz = z;
//         fma_ru = std::fma(vx, vy, vz);
//     }
    
//     std::cout << "  Round-down: " << std::setprecision(17) << fma_rd << " = ";
//     print_float_bits(fma_rd);
//     std::cout << "\n  Round-up:   " << fma_ru << " = ";
//     print_float_bits(fma_ru);
//     std::cout << "\n  Difference: " << (fma_ru != fma_rd ? "DIFFERENT ✓" : "SAME ✗") << "\n\n";
    
//     // 测试 4: 验证舍入模式是否真正改变了
//     std::cout << "Rounding mode check:\n";
//     std::cout << "  Current mode: ";
//     int mode = std::fegetround();
//     switch(mode) {
//         case FE_TONEAREST: std::cout << "FE_TONEAREST\n"; break;
//         case FE_UPWARD: std::cout << "FE_UPWARD\n"; break;
//         case FE_DOWNWARD: std::cout << "FE_DOWNWARD\n"; break;
//         case FE_TOWARDZERO: std::cout << "FE_TOWARDZERO\n"; break;
//         default: std::cout << "UNKNOWN\n";
//     }
//     std::cout << "\n";
// }

// void test_compute_sft() {
//     std::cout << "=== Testing compute_sft ===\n\n";
    
//     const float log2P = 7.0f; // 量化到 [-64, 64]
    
//     struct TestCase {
//         double amax;
//         double vecnrm;
//         const char* desc;
//     };
    
//     TestCase cases[] = {
//         {1.0, 10.0, "Normal case"},
//         {0.5, 5.0, "Small amax"},
//         {10.0, 100.0, "Large values"},
//         {1e-5, 1e-3, "Small values"},
//         {1.234567, 9.876543, "Arbitrary values"},
//         {0.0, 1.0, "Zero amax"},
//         {1.0, 0.0, "Zero vecnrm"},
//         {1.5, 15.5, "Non-power-of-2"},
//         {2.0, 8.0, "Powers of 2"},
//         {0.125, 0.25, "Small powers of 2"},
//     };
    
//     std::cout << std::setprecision(6) << std::fixed;
    
//     for (const auto& tc : cases) {
//         int16_t result = compute_sft_fp64_exact(tc.amax, tc.vecnrm, log2P);
        
//         // 详细中间值
//         int exp_vecnrm = Tilogb_double(tc.vecnrm);
//         int exp_amax = Tilogb_double(tc.amax);
        
//         std::cout << "Case: " << tc.desc << "\n";
//         std::cout << "  amax    = " << std::setw(12) << tc.amax 
//                   << "  ilogb=" << std::setw(4) << exp_amax << "\n";
//         std::cout << "  vecnrm  = " << std::setw(12) << tc.vecnrm 
//                   << "  ilogb=" << std::setw(4) << exp_vecnrm << "\n";
//         std::cout << "  result  = " << std::setw(6) << result << "\n\n";
//     }
// }

// int main() {
//     std::cout << std::boolalpha;
    
//     test_magic_constant();
//     test_rounding_functions();
//     test_compute_sft();
    
//     return 0;
// }


// 用于对比 CUDA 和 CPU 版本 compute_sft 的输出
// 使用方法：
// 1. 在 CUDA 端运行这些测试用例，记录输出
// 2. 在 CPU 端运行相同测试用例
// 3. 逐个对比结果

#include <iostream>
#include <iomanip>
#include <cmath>
#include <cfenv>
#include <cstdint>
#include <algorithm>
#include <bit>

// [复制之前的所有辅助函数和 compute_sft 实现]

static inline int Tilogb_double(double in) {
    return (in == 0.0) ? 0 : std::ilogb(in);
}

class RoundingModeGuard {
    int old_mode;
public:
    explicit RoundingModeGuard(int new_mode) {
        old_mode = std::fegetround();
        std::fesetround(new_mode);
    }
    ~RoundingModeGuard() {
        std::fesetround(old_mode);
    }
};

static inline float double2float_ru(double x) {
    RoundingModeGuard guard(FE_UPWARD);
    volatile double vx = x;
    return static_cast<float>(vx);
}

static inline float fadd_ru(float a, float b) {
    RoundingModeGuard guard(FE_UPWARD);
    volatile float va = a, vb = b;
    return va + vb;
}

static inline float fmaf_rd(float a, float b, float c) {
    RoundingModeGuard guard(FE_DOWNWARD);
    volatile float va = a, vb = b, vc = c;
    return std::fma(va, vb, vc);
}

static inline int float2int_rd(float x) {
    return static_cast<int>(std::floor(x));
}

static inline constexpr float get_cuda_half_magic() {
    return 0x1.000006p-1f;
}

constexpr float CUDA_HALF_MAGIC = get_cuda_half_magic();

static inline int16_t compute_sft_fp64_exact(
    double amax,
    double vecnrm,
    float log2P
) {
    if (vecnrm == 0.0) {
        const int sft_cap = float2int_rd(log2P - 1.0f);
        return static_cast<int16_t>(sft_cap - Tilogb_double(amax));
    }
    
    const int exponent = Tilogb_double(vecnrm);
    const double normalized = std::scalbn(vecnrm, -exponent);
    const float vecnrmf = double2float_ru(normalized);
    const float log2vnrm = fadd_ru(std::log2f(vecnrmf), static_cast<float>(exponent));
    const float tmp = fmaf_rd(-CUDA_HALF_MAGIC, log2vnrm, log2P);
    const int sft2 = float2int_rd(tmp);
    const int sft_cap = float2int_rd(log2P - 1.0f);
    const int sft_tmp = std::min(sft_cap, sft2);
    
    return static_cast<int16_t>(sft_tmp - Tilogb_double(amax));
}

// 测试用例结构
struct TestCase {
    double amax;
    double vecnrm;
    float log2P;
    const char* description;
};

void run_comparison_tests() {
    // 测试用例 - 请在 CUDA 端运行相同的用例
    TestCase test_cases[] = {
        // 基础测试
        {1.0, 10.0, 7.0f, "Basic: amax=1, vecnrm=10"},
        {0.5, 5.0, 7.0f, "Small amax: 0.5, 5.0"},
        {10.0, 100.0, 7.0f, "Large: 10, 100"},
        
        // 边界情况
        {0.0, 1.0, 7.0f, "Zero amax"},
        {1.0, 0.0, 7.0f, "Zero vecnrm"},
        {0.0, 0.0, 7.0f, "Both zero"},
        
        // 2的幂
        {1.0, 1.0, 7.0f, "Powers of 2: 1, 1"},
        {2.0, 4.0, 7.0f, "Powers of 2: 2, 4"},
        {0.25, 0.5, 7.0f, "Powers of 2: 0.25, 0.5"},
        
        // 非2的幂
        {1.5, 10.5, 7.0f, "Non-power: 1.5, 10.5"},
        {3.7, 27.3, 7.0f, "Non-power: 3.7, 27.3"},
        
        // 极小值
        {1e-10, 1e-8, 7.0f, "Very small"},
        {1e-100, 1e-90, 7.0f, "Extremely small"},
        
        // 极大值
        {1e10, 1e12, 7.0f, "Very large"},
        
        // 不同的 log2P 值
        {1.0, 10.0, 3.0f, "log2P=3"},
        {1.0, 10.0, 15.0f, "log2P=15"},
        
        // 边界附近的值
        {std::nextafter(1.0, 2.0), 10.0, 7.0f, "amax = 1 + epsilon"},
        {1.0, std::nextafter(10.0, 20.0), 7.0f, "vecnrm = 10 + epsilon"},
    };
    
    std::cout << "=== CPU compute_sft Test Results ===\n";
    std::cout << "Format: amax, vecnrm, log2P => result\n";
    std::cout << "Copy these results and compare with CUDA output\n\n";
    
    for (size_t i = 0; i < sizeof(test_cases) / sizeof(test_cases[0]); ++i) {
        const auto& tc = test_cases[i];
        int16_t result = compute_sft_fp64_exact(tc.amax, tc.vecnrm, tc.log2P);
        
        std::cout << std::setw(3) << i << ": ";
        std::cout << std::scientific << std::setprecision(17);
        std::cout << tc.amax << ", " << tc.vecnrm << ", ";
        std::cout << std::fixed << std::setprecision(1) << tc.log2P;
        std::cout << " => " << std::setw(6) << result;
        std::cout << "  // " << tc.description << "\n";
    }
    
    std::cout << "\n=== Detailed Analysis for Key Cases ===\n";
    
    // 详细分析几个关键用例
    TestCase detailed[] = {
        {1.0, 10.0, 7.0f, "Normal case"},
        {1.234567, 9.876543, 7.0f, "Arbitrary values"},
    };
    
    for (const auto& tc : detailed) {
        std::cout << "\n--- " << tc.description << " ---\n";
        std::cout << "Input:\n";
        std::cout << "  amax   = " << std::setprecision(17) << tc.amax << "\n";
        std::cout << "  vecnrm = " << tc.vecnrm << "\n";
        std::cout << "  log2P  = " << std::setprecision(1) << tc.log2P << "\n";
        
        // 中间值
        int exp_vecnrm = Tilogb_double(tc.vecnrm);
        int exp_amax = Tilogb_double(tc.amax);
        double normalized = std::scalbn(tc.vecnrm, -exp_vecnrm);
        float vecnrmf = double2float_ru(normalized);
        float log2vnrm = fadd_ru(std::log2f(vecnrmf), static_cast<float>(exp_vecnrm));
        float tmp = fmaf_rd(-CUDA_HALF_MAGIC, log2vnrm, tc.log2P);
        int sft2 = float2int_rd(tmp);
        int sft_cap = float2int_rd(tc.log2P - 1.0f);
        int sft_tmp = std::min(sft_cap, sft2);
        int16_t result = static_cast<int16_t>(sft_tmp - exp_amax);
        
        std::cout << "Intermediate values:\n";
        std::cout << "  ilogb(vecnrm)  = " << exp_vecnrm << "\n";
        std::cout << "  normalized     = " << std::setprecision(17) << normalized << "\n";
        std::cout << "  vecnrmf        = " << std::setprecision(9) << vecnrmf << "\n";
        std::cout << "  log2vnrm       = " << log2vnrm << "\n";
        std::cout << "  tmp (FMA)      = " << tmp << "\n";
        std::cout << "  sft2           = " << sft2 << "\n";
        std::cout << "  sft_cap        = " << sft_cap << "\n";
        std::cout << "  sft_tmp        = " << sft_tmp << "\n";
        std::cout << "  ilogb(amax)    = " << exp_amax << "\n";
        std::cout << "Result: " << result << "\n";
    }
}

int main() {
    run_comparison_tests();
    return 0;
}