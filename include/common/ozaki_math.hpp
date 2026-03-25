#pragma once

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cfenv>
#include <algorithm>
#include <bit>
#include <iostream> // debug

#include "ozaki_traits.hpp"


namespace oz2 {

template<typename T>
static inline T Tabs(T x) {
    return std::fabs(x);
}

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

static inline float int2float_rn(int x) {
    // 保存当前舍入模式
    int old_mode = std::fegetround();
    // 设置为最近偶数舍入模式
    std::fesetround(FE_TONEAREST);
    
    // 使用volatile确保强制舍入操作
    volatile float result = static_cast<float>(x);
    
    // 恢复原始舍入模式
    std::fesetround(old_mode);
    
    return result;
}

static inline int float2int_rd(float x) {
    return static_cast<int>(std::floor(x));
}

constexpr float CUDA_HALF_MAGIC = 0x1.000006p-1f;


static inline int64_t fp2int_rz(double in) {
    // 保存当前舍入模式
    int old_mode = std::fegetround();
    // 设置为向零舍入模式
    std::fesetround(FE_TOWARDZERO);
    
    // 使用volatile确保强制舍入
    volatile double vx = in;
    int64_t result = static_cast<int64_t>(vx);
    
    // 恢复原始舍入模式
    std::fesetround(old_mode);
    return result;
}


// ============================================================================
// 类型特性和常量
// ============================================================================

template<typename T>
struct fp_traits;

template<>
struct fp_traits<float> {
    using int_type = uint32_t;
    static constexpr int bits = 32;
    static constexpr int exp_bits = 8;
    static constexpr int sig_bits = 23;
    static constexpr int bias = 127;
    static constexpr int_type exp_mask = 0x7F800000u;
    static constexpr int_type sig_mask = 0x007FFFFFu;
    static constexpr int_type sign_mask = 0x80000000u;
    static constexpr int_type one = 1u;
};

template<>
struct fp_traits<double> {
    using int_type = uint64_t;
    static constexpr int bits = 64;
    static constexpr int exp_bits = 11;
    static constexpr int sig_bits = 52;
    static constexpr int bias = 1023;
    static constexpr int_type exp_mask = 0x7FF0000000000000uLL;
    static constexpr int_type sig_mask = 0x000FFFFFFFFFFFFFuLL;
    static constexpr int_type sign_mask = 0x8000000000000000uLL;
    static constexpr int_type one = 1uLL;
};

// ============================================================================
// 位操作辅助函数
// ============================================================================

template<typename T>
inline typename fp_traits<T>::int_type fp_as_int(T value) {
    typename fp_traits<T>::int_type result;
    static_assert(sizeof(T) == sizeof(typename fp_traits<T>::int_type),
                  "Size mismatch");
    std::memcpy(&result, &value, sizeof(T));
    return result;
}

template<typename T>
inline int extract_exp(typename fp_traits<T>::int_type bits) {
    constexpr auto traits = fp_traits<T>();
    if constexpr (std::is_same_v<T, float>) {
        return static_cast<int>((bits & traits.exp_mask) >> traits.sig_bits);
    } else {
        return static_cast<int>((bits & traits.exp_mask) >> traits.sig_bits);
    }
}

template<typename T>
inline typename fp_traits<T>::int_type extract_significand(typename fp_traits<T>::int_type bits) {
    constexpr auto traits = fp_traits<T>();
    return bits & traits.sig_mask;
}

// 计算前导零的数量（对于非零值）
template<typename T>
inline int countlz(typename fp_traits<T>::int_type value) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Only float and double supported");
    
    if (value == 0) return fp_traits<T>::bits;
    
    if constexpr (std::is_same_v<T, float>) {
        // C++20 有 std::countl_zero，但为了兼容性我们实现自己的版本
        uint32_t x = static_cast<uint32_t>(value);
        if (x == 0) return 32;
        int n = 0;
        if ((x & 0xFFFF0000) == 0) { n += 16; x <<= 16; }
        if ((x & 0xFF000000) == 0) { n += 8; x <<= 8; }
        if ((x & 0xF0000000) == 0) { n += 4; x <<= 4; }
        if ((x & 0xC0000000) == 0) { n += 2; x <<= 2; }
        if ((x & 0x80000000) == 0) { n += 1; }
        return n;
    } else {
        uint64_t x = static_cast<uint64_t>(value);
        if (x == 0) return 64;
        int n = 0;
        if ((x & 0xFFFFFFFF00000000uLL) == 0) { n += 32; x <<= 32; }
        if ((x & 0xFFFF000000000000uLL) == 0) { n += 16; x <<= 16; }
        if ((x & 0xFF00000000000000uLL) == 0) { n += 8; x <<= 8; }
        if ((x & 0xF000000000000000uLL) == 0) { n += 4; x <<= 4; }
        if ((x & 0xC000000000000000uLL) == 0) { n += 2; x <<= 2; }
        if ((x & 0x8000000000000000uLL) == 0) { n += 1; }
        return n;
    }
}

template<typename T>
inline T int_as_fp(typename fp_traits<T>::int_type bits) {
    T result;
    std::memcpy(&result, &bits, sizeof(T));
    return result;
}

template<typename T>
inline typename fp_traits<T>::int_type extract_sign(typename fp_traits<T>::int_type bits) {
    return bits & fp_traits<T>::sign_mask;
}



//=====================================================
// Return trunc(scalbn(in, sft))
//=====================================================
template <typename T>
T T2int_fp(T in, const int sft) {
    using traits = fp_traits<T>;
    using int_t = typename traits::int_type;

    int_t bits = fp_as_int<T>(in);
    const int_t sign = extract_sign<T>(bits);
    int exp_biased = extract_exp<T>(bits);
    int_t significand = extract_significand<T>(bits);

    // 1. 处理规约数 (Normalized numbers)
    if (exp_biased != 0) {
        exp_biased += sft;

        // 下溢：缩放后结果绝对值小于 1
        if (exp_biased < traits::bias) {
            return int_as_fp<T>(sign); // 返回带符号的 0.0
        }

        // 无需截断：实际指数已经大于尾数精度位，结果本身就是整数
        if (exp_biased >= (traits::bias + traits::sig_bits)) {
            bits = sign | (static_cast<int_t>(exp_biased) << traits::sig_bits) | significand;
            return int_as_fp<T>(bits);
        }

        // 需要截断小数部分：bias <= exp_biased < bias + sig_bits
        // 显式补充隐藏位 1
        significand |= (traits::one << traits::sig_bits);
        
        // 计算需要抹除的小数位数
        int chop_bits = (traits::bias + traits::sig_bits) - exp_biased;
        int_t mask = static_cast<int_t>(-1) << chop_bits;
        
        // 抹除小数并重新移除隐藏位
        significand = (significand & mask) & traits::sig_mask;
        
        bits = sign | (static_cast<int_t>(exp_biased) << traits::sig_bits) | significand;
        return int_as_fp<T>(bits);
    }

    // 2. 处理非规约数 (Subnormal numbers) 或 0
    if (significand == 0) {
        return in; // 0 直接返回
    }

    // 计算非规约数的实际指数位置
    int lz = countlz<T>(significand) - (traits::bits - traits::sig_bits);
    int e = traits::bias - lz + sft; // 实际偏置指数

    if (e < traits::bias) {
        return int_as_fp<T>(sign);
    }

    // 重新规格化并应用掩码截断
    int_t frac_full = (significand << (lz + 1)) & traits::sig_mask;
    int chop_bits = traits::sig_bits - (e - traits::bias);
    if (chop_bits > 0) {
        int_t mask = static_cast<int_t>(-1) << chop_bits;
        frac_full &= mask;
    }

    bits = sign | (static_cast<int_t>(e) << traits::sig_bits) | frac_full;
    return int_as_fp<T>(bits);
}

// double 特化版本
static inline double double2int_fp(double in, const int sft){
    return T2int_fp<double> (in, sft);
}

// // 复数特化版本
// struct ComplexDouble { double x, y; };
// struct ComplexFloat { float x, y; };

// inline ComplexDouble T2int_fp_complex(ComplexDouble in, const int sft) {
//     return { T2int_fp<double>(in.x, sft), T2int_fp<double>(in.y, sft) };
// }

// ============================================================================
// 主要函数：T2int_8i 的 CPU 版本
// ============================================================================

// 函数功能：返回 int8_t(ceil(scalbn(fabs(in), sft)))
// 其中 scalbn(x, n) = x * 2^n
template <typename T>
static inline int8_t T2int_8i(T in, int sft) {
    using int_type = typename fp_traits<T>::int_type;
    constexpr auto traits = fp_traits<T>();
    
    // 取绝对值（通过清除符号位）
    int_type bits_full = fp_as_int(in);
    bits_full &= ~traits.sign_mask;  // 清除符号位，相当于fabs
    
    int exp_biased = extract_exp<T>(bits_full);
    int_type significand = extract_significand<T>(bits_full);
    int_type result;
    
    if (exp_biased != 0) {
        // 规格化数：尾数有隐含的1
        significand |= (traits.one << traits.sig_bits);
        int shift_amount = (traits.bias + traits.sig_bits) - exp_biased - sft;
        
        // 向上取整：(significand + divisor - 1) / divisor
        // 其中 divisor = 1 << shift_amount
        int_type divisor = traits.one << shift_amount;
        result = (significand + divisor - 1) >> shift_amount;
        
        // 转换为int8_t（注意：原函数没有处理溢出，这里也不处理）
        return static_cast<int8_t>(result);
    }
    
    // 指数为0的情况：非规格化数或零
    if (significand == 0) {
        return 0;
    }
    
    // 非规格化数：计算前导零
    int lz = (traits.bits - traits.sig_bits) - countlz<T>(significand);
    significand <<= (2 - lz);
    int shift_amount = (traits.bias + traits.sig_bits) - lz - sft;
    
    int_type divisor = traits.one << shift_amount;
    result = (significand + divisor - 1) >> shift_amount;
    
    return static_cast<int8_t>(result);
}

// ============================================================================
// 双精度特化版本
// ============================================================================
static inline int8_t double2int_8i(double in, int sft) {
    return T2int_8i<double>(in, sft);
}

static inline int8_t float2int_8i(float in, int sft) {
    return T2int_8i<float>(in, sft);
}


// static inline int8_t mod_8i(double a, table::tab_t<double> val) {
//     double tmp_d = std::fma(std::rint(a * val.f64.y), val.f64.x, a);
//     return static_cast<int8_t>(tmp_d);
// }
template <int ITER>
static inline int8_t mod_8i(double a, table::tab_t<double> val);

template <> 
inline int8_t mod_8i<1>(double a, table::tab_t<double> val) {
    double tmp_d = std::fma(std::rint(a * val.f64.y), val.f64.x, a);
    return static_cast<int8_t>(tmp_d);
}
template <>
inline int8_t mod_8i<2>(double a, table::tab_t<double> val) {
    float tmp1 = static_cast<float>(std::fma(std::rint(a * val.f64.y), val.f64.x, a));
    float tmp2 = std::fmaf(std::rintf(tmp1 * val.f32.y), val.f32.x, tmp1);
    return static_cast<int8_t>(tmp2);
}
template <>
inline int8_t mod_8i<3>(double a, table::tab_t<double> val) {
    float tmp1 = static_cast<float>(std::fma(std::rint(a * val.f64.y), val.f64.x, a));
    float tmp2 = std::fmaf(std::rintf(tmp1 * val.f32.y), val.f32.x, tmp1);
    tmp1       = std::fmaf(std::rintf(tmp2 * val.f32.y), val.f32.x, tmp2);
    return static_cast<int8_t>(tmp1);
}
template <>
inline int8_t mod_8i<4>(double a, table::tab_t<double> val) {
    float tmp1 = static_cast<float>(std::fma(std::rint(a * val.f64.y), val.f64.x, a));
    float tmp2 = std::fmaf(std::rintf(tmp1 * val.f32.y), val.f32.x, tmp1);
    tmp1       = std::fmaf(std::rintf(tmp2 * val.f32.y), val.f32.x, tmp2);
    tmp2       = std::fmaf(std::rintf(tmp1 * val.f32.y), val.f32.x, tmp1);
    return static_cast<int8_t>(tmp2);
}


// static inline int8_t mod_8i_256(double a){
//     auto i = fp2int_rz(a);
//     return static_cast<int8_t>(i);
// }
// ============================================================================
// mod_8i_256函数 - CPU版本
// ============================================================================

// ITER=1的特殊情况
template <int ITER>
static inline int8_t mod_8i_256(double a) {
    static_assert(ITER >= 1, "ITER must be at least 1");
    
    if constexpr (ITER == 1) {
        // |a| < 2^31 holds!
        auto i = fp2int_rz(a);
        return static_cast<int8_t>(i);
    } else {
        // if |a| >= fp<T>::th, LSB 8-bit is 0000'0000!
        double abs_a = std::fabs(a);
        int64_t i = fp2int_rz(a);
        int64_t mask = -static_cast<int64_t>(abs_a < fp<double>::th);
        return static_cast<int8_t>(i & mask);
    }
}

// 为了方便使用，提供几个常见ITER值的显式实例化
template <>
inline int8_t mod_8i_256<1>(double a) {
    auto i = fp2int_rz(a);
    return static_cast<int8_t>(i);
}

template <>
inline int8_t mod_8i_256<2>(double a) {
    double abs_a = std::fabs(a);
    int64_t i = fp2int_rz(a);
    int64_t mask = -static_cast<int64_t>(abs_a < fp<double>::th);
    return static_cast<int8_t>(i & mask);
}

template <>
inline int8_t mod_8i_256<3>(double a) {
    double abs_a = std::fabs(a);
    int64_t i = fp2int_rz(a);
    int64_t mask = -static_cast<int64_t>(abs_a < fp<double>::th);
    return static_cast<int8_t>(i & mask);
}

template <>
inline int8_t mod_8i_256<4>(double a) {
    double abs_a = std::fabs(a);
    int64_t i = fp2int_rz(a);
    int64_t mask = -static_cast<int64_t>(abs_a < fp<double>::th);
    return static_cast<int8_t>(i & mask);
}



// ============================================================================
// 按行计算 amax 和 vecnrm（用于 compute_sftA）
// ============================================================================

struct RowStats {
    double amax;
    double vecnrm;  // 平方和
};

static RowStats compute_row_stats(
    size_t k,
    const double* row_ptr,
    size_t lda
) {
    double amax = 0.0;
    double sum = 0.0;
    
    for (size_t col = 0; col < k; ++col) {
        const double val = std::abs(row_ptr[col]);
        amax = std::max(amax, val);
        
        // 向上舍入的平方累加（模拟 CUDA 的 Tsqr_add_ru）
        RoundingModeGuard guard(FE_UPWARD);
        volatile double vval = val;
        sum += vval * vval;
    }
    
    return {amax, sum};
}



// ============================================================================
// 按列计算 amax 和 vecnrm（用于 compute_sftB）
// ============================================================================

static RowStats compute_col_stats(
    size_t k,
    const double* col_ptr,
    size_t ldb
) {
    double amax = 0.0;
    double sum = 0.0;
    
    for (size_t i = 0; i < k; ++i) {
        const double val = std::abs(col_ptr[i * ldb]);
        amax = std::max(amax, val);
        
        RoundingModeGuard guard(FE_UPWARD);
        volatile double vval = val;
        sum += vval * vval;
    }
    
    return {amax, sum};
}


// 查找行最大值（行主序）
static inline int find_max_rowwise(
    size_t m,
    size_t n,
    size_t row,
    int32_t* C32i,
    size_t ldc32i
) {
    if (row >= m) return 0;
    
    int max_val = 0;
    const int* row_ptr = C32i + row * ldc32i;
    
    for (size_t col = 0; col < n; ++col) {
        int val = std::abs(row_ptr[col]);
        if (val > max_val) max_val = val;
    }
    
    return max_val;
}


// 查找列最大值（行主序）
static inline int find_max_colwise(
    size_t m,
    int32_t* C32i,
    size_t col,
    size_t ldc32i
) {
    int max_val = 0;
    
    for (size_t row = 0; row < m; ++row) {
        int val = std::abs(C32i[row * ldc32i + col]);
        if (val > max_val) max_val = val;
    }
    
    return max_val;
}


} // oz2