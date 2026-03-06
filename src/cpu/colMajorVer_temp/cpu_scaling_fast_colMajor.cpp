// #include <cmath>
// #include <cstdint>
// #include <algorithm>
// #include <iostream> // debug

// #include <cfenv>
// #include <cstdint>
// #include <algorithm>
// #include <bit>

// #include "../common/table.hpp"
// #include "../common/ozaki_traits.hpp"

// namespace oz2 {
// namespace cpu {
// namespace fast {

//     static inline int Tilogb_double(double in) {
//         return (in == 0.0) ? 0 : std::ilogb(in);
//     }
    
//     class RoundingModeGuard {
//         int old_mode;
//     public:
//         explicit RoundingModeGuard(int new_mode) {
//             old_mode = std::fegetround();
//             std::fesetround(new_mode);
//         }
//         ~RoundingModeGuard() {
//             std::fesetround(old_mode);
//         }
//     };
    
//     static inline float double2float_ru(double x) {
//         RoundingModeGuard guard(FE_UPWARD);
//         volatile double vx = x;
//         return static_cast<float>(vx);
//     }
    
//     static inline float fadd_ru(float a, float b) {
//         RoundingModeGuard guard(FE_UPWARD);
//         volatile float va = a, vb = b;
//         return va + vb;
//     }
    
//     static inline float fmaf_rd(float a, float b, float c) {
//         RoundingModeGuard guard(FE_DOWNWARD);
//         volatile float va = a, vb = b, vc = c;
//         return std::fma(va, vb, vc);
//     }
    
//     static inline int float2int_rd(float x) {
//         return static_cast<int>(std::floor(x));
//     }
    
//     static inline constexpr float get_cuda_half_magic() {
//         return 0x1.000006p-1f;
//     }
    
//     constexpr float CUDA_HALF_MAGIC = get_cuda_half_magic();
    
//     static inline int16_t compute_sft_fp64_exact(
//         double amax,
//         double vecnrm,
//         float log2P
//     ) {
//         if (vecnrm == 0.0) {
//             const int sft_cap = float2int_rd(log2P - 1.0f);
//             return static_cast<int16_t>(sft_cap - Tilogb_double(amax));
//         }
        
//         const int exponent = Tilogb_double(vecnrm);
//         const double normalized = std::scalbn(vecnrm, -exponent);
//         const float vecnrmf = double2float_ru(normalized);
//         const float log2vnrm = fadd_ru(std::log2f(vecnrmf), static_cast<float>(exponent));
//         const float tmp = fmaf_rd(-CUDA_HALF_MAGIC, log2vnrm, log2P);
//         const int sft2 = float2int_rd(tmp);
//         const int sft_cap = float2int_rd(log2P - 1.0f);
//         const int sft_tmp = std::min(sft_cap, sft2);
        
//         return static_cast<int16_t>(sft_tmp - Tilogb_double(amax));
//     }



// static inline int16_t compute_sft_fp64_fast(
//     double amax,
//     double vecnrm,
//     float log2P
// ) {
//     if (amax == 0.0 || vecnrm == 0.0) {
//         return 0;
//     }

//     // log2(vecnrm)
//     const double log2vnrm = std::log2(vecnrm);

//     // floor(log2P - 0.5*log2(vecnrm))
//     const int sft2 = static_cast<int>(
//         std::floor(log2P - 0.5 * log2vnrm)
//     );

//     // min(log2P - 1, sft2)
//     const int sft_cap = static_cast<int>(std::floor(log2P - 1.0f));
//     const int sft_tmp = std::min(sft_cap, sft2);

//     // subtract exponent of max element
//     return static_cast<int16_t>(sft_tmp - std::ilogb(amax));
// }



// static void compute_sftA_cpu(
//     size_t m,
//     size_t k,
//     const double* A,
//     size_t lda,
//     int16_t* sftA,
//     float log2P
// ) {
//     for (size_t row = 0; row < m; ++row) {
//         double amax = 0.0;
//         double vecnrm = 0.0;

//         for (size_t col = 0; col < k; ++col) {
//             const double v = A[col * lda + row];
//             amax = std::max(amax, std::abs(v));
//             vecnrm = std::fma(v, v, vecnrm);
//         }

//         //const int16_t sft = compute_sft_fp64_fast(amax, vecnrm, log2P);
//         const int16_t sft = compute_sft_fp64_exact(amax, vecnrm, log2P);
//         sftA[row] = static_cast<int16_t>(-sft);
//         std::cout << sft << ' ';
//         std::cout << '\n';
//     }
// }

// static void compute_sftB_cpu(
//     size_t k,
//     size_t n,
//     const double* B,
//     size_t ldb,
//     int16_t* sftB,
//     float log2P
// ) {
//     for (size_t col = 0; col < n; ++col) {
//         double amax = 0.0;
//         double vecnrm = 0.0;

//         const double* ptr = B + col * ldb;
//         for (size_t i = 0; i < k; ++i) {
//             const double v = ptr[i];
//             amax = std::max(amax, std::abs(v));
//             vecnrm = std::fma(v, v, vecnrm);
//         }

//         //const int16_t sft = compute_sft_fp64_fast(amax, vecnrm, log2P);
//         const int16_t sft = compute_sft_fp64_exact(amax, vecnrm, log2P);
//         sftB[col] = static_cast<int16_t>(-sft);
//     }
// }


// static void scalingA_cpu(
//     size_t m,
//     size_t k,
//     size_t num_moduli,
//     const double* A,
//     size_t lda,
//     int8_t* A8i,
//     size_t lda8i,
//     size_t incA8i,
//     const int16_t* sftA
// ) {
//     for (size_t row = 0; row < m; ++row) {
//         const int16_t sft = -sftA[row];

//         for (size_t col = 0; col < k; ++col) {
//             const double v = A[col * lda + row];
//             const int64_t q = static_cast<int64_t>(std::scalbn(v, sft));

//             // base address: column-major, transposed
//             int8_t* out = A8i + row * lda8i + col;

//             // mod 256
//             out[0] = static_cast<int8_t>(q);

//             // other moduli
//             for (size_t j = 1; j < num_moduli; ++j) {
//                 const int p = table::moduli_i[j - 1].x;
//                 int r = static_cast<int>(q % p);
//                 if (r < 0) r += p;
//                 out[j * incA8i] = static_cast<int8_t>(r);
//             }
//         }
//     }
// }


// static void scalingB_cpu(
//     size_t k,
//     size_t n,
//     size_t num_moduli,
//     const double* B,
//     size_t ldb,
//     int8_t* B8i,
//     size_t ldb8i,
//     size_t incB8i,
//     const int16_t* sftB
// ) {
//     for (size_t col = 0; col < n; ++col) {
//         const int16_t sft = -sftB[col];
//         const double* in = B + col * ldb;
//         int8_t* out = B8i + col * ldb8i;

//         for (size_t i = 0; i < k; ++i) {
//             const int64_t q = static_cast<int64_t>(std::scalbn(in[i], sft));

//             out[i] = static_cast<int8_t>(q);

//             for (size_t j = 1; j < num_moduli; ++j) {
//                 const int p = table::moduli_i[j - 1].x;
//                 int r = static_cast<int>(q % p);
//                 if (r < 0) r += p;
//                 out[j * incB8i + i] = static_cast<int8_t>(r);
//             }
//         }
//     }
// }


// void scaling_fast_fp64(
//     size_t m,
//     size_t n,
//     size_t k,
//     unsigned num_moduli,
//     const double* A,
//     size_t lda,
//     int8_t* A8i,
//     size_t lda8i,
//     size_t incA8i,
//     int16_t* sftA,
//     const double* B,
//     size_t ldb,
//     int8_t* B8i,
//     size_t ldb8i,
//     size_t incB8i,
//     int16_t* sftB
// ) {
//     const unsigned table_idx = num_moduli-2;
//     const float log2P = table::fast::log2P[table_idx];

//     compute_sftA_cpu(m, k, A, lda, sftA, log2P);
//     compute_sftB_cpu(k, n, B, ldb, sftB, log2P);

//     scalingA_cpu(m, k, num_moduli, A, lda, A8i, lda8i, incA8i, sftA);
//     scalingB_cpu(k, n, num_moduli, B, ldb, B8i, ldb8i, incB8i, sftB);
// }

// } // namespace fast
// } // namespace cpu
// } // namespace oz2


#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cfenv>
#include <algorithm>
#include <bit>
#include <iostream> // debug

#include "../common/table.hpp"
#include "../common/ozaki_traits.hpp"

namespace oz2 {
namespace cpu {
namespace fast {


// ============================================================================
// CUBLAS 操作类型定义
// ============================================================================
enum class CublasOperation {
    N = 0,  // 不转置
    T = 1,  // 转置
    C = 2   // 共轭转置（这里不使用）
};

// ============================================================================
// 辅助函数（之前已实现）
// ============================================================================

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

constexpr float CUDA_HALF_MAGIC = 0x1.000006p-1f;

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
        const double val = std::abs(row_ptr[col * lda]);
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
    const double* col_ptr
) {
    double amax = 0.0;
    double sum = 0.0;
    
    for (size_t i = 0; i < k; ++i) {
        const double val = std::abs(col_ptr[i]);
        amax = std::max(amax, val);
        
        RoundingModeGuard guard(FE_UPWARD);
        volatile double vval = val;
        sum += vval * vval;
    }
    
    return {amax, sum};
}

// ============================================================================
// compute_sftA_cpu: 按行计算 sft（对应 compute_sftA_kernel）
// ============================================================================

static void compute_sftA_cpu(
    size_t m,
    size_t k,
    const double* A,
    size_t lda,
    int16_t* sftA,
    float log2P
) {
    for (size_t row = 0; row < m; ++row) {
        const double* row_ptr = A + row;
        auto stats = compute_row_stats(k, row_ptr, lda);
        
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftA[row] = -sft;  // 注意：CUDA 存储的是 -sft
        std::cout << sft << '\n'; // debug
    }
}

// ============================================================================
// compute_sftB_cpu: 按列计算 sft（对应 scalingB_kernel 中的计算）
// ============================================================================

static void compute_sftB_cpu(
    size_t k,
    size_t n,
    const double* B,
    size_t ldb,
    int16_t* sftB,
    float log2P
) {
    for (size_t col = 0; col < n; ++col) {
        const double* col_ptr = B + col * ldb;
        auto stats = compute_col_stats(k, col_ptr);
        
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftB[col] = -sft;
        //std::cout << sft << '\n'; // debug
    }
}

// ============================================================================
// scalingA_cpu: 转置并缩放（m×k → k×m）
// ============================================================================

static void scalingA_cpu(
    size_t m,
    size_t k,
    size_t num_moduli,
    const double* A,
    size_t lda,
    int8_t* A8i,
    size_t lda8i,
    size_t incA8i,
    const int16_t* sftA
) {
    for (size_t row = 0; row < m; ++row) {
        const int16_t sft = -sftA[row];

        for (size_t col = 0; col < k; ++col) {
            const double v = A[col * lda + row];
            const int64_t q = static_cast<int64_t>(std::scalbn(v, sft));

            // 输出地址：转置后为 row × lda8i + col
            int8_t* out = A8i + row * lda8i + col;

            // mod 256
            out[0] = static_cast<int8_t>(q);

            // 其他模数
            for (size_t j = 1; j < num_moduli; ++j) {
                const int p = table::moduli_i[j - 1].x;
                int r = static_cast<int>(q % p);
                if (r < 0) r += p;
                out[j * incA8i] = static_cast<int8_t>(r);

                if(r < 0){ // debug
                    std::cout << "r = " << r << '\n';
                }
            }
        }
    }
}

// // ============================================================================
// // scalingB_cpu: 不转置，按列缩放（k×n → k×n）
// // ============================================================================

// static void scalingB_cpu(
//     size_t k,
//     size_t n,
//     size_t num_moduli,
//     const double* B,
//     size_t ldb,
//     int8_t* B8i,
//     size_t ldb8i,
//     size_t incB8i,
//     const int16_t* sftB
// ) {
//     for (size_t col = 0; col < n; ++col) {
//         const int16_t sft = -sftB[col];
//         const double* in = B + col * ldb;
//         int8_t* out = B8i + col * ldb8i;

//         for (size_t i = 0; i < k; ++i) {
//             const int64_t q = static_cast<int64_t>(std::scalbn(in[i], sft));

//             out[i] = static_cast<int8_t>(q);

//             for (size_t j = 1; j < num_moduli; ++j) {
//                 const int p = table::moduli_i[j - 1].x;
//                 int r = static_cast<int>(q % p);
//                 if (r < 0) r += p;
//                 out[j * incB8i + i] = static_cast<int8_t>(r);
//             }
//         }
//     }
// }

// ============================================================================
// scalingB_no_transpose_cpu: 保持维度不变（对应 CUDA 的 scalingB_kernel）
// ============================================================================

static void scalingB_no_transpose_cpu(
    size_t k,
    size_t m,  // 注意：这里是列数
    size_t num_moduli,
    const double* A,  // 虽然叫 A，但逻辑和 B 一样
    size_t lda,
    int8_t* A8i,
    size_t lda8i,
    size_t incA8i,
    int16_t* sftA,
    float log2P
) {
    // 每列独立处理
    for (size_t col = 0; col < m; ++col) {
        const double* col_ptr = A + col * lda;
        
        // 计算该列的 amax 和 vecnrm
        auto stats = compute_col_stats(k, col_ptr);
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftA[col] = -sft;
        std::cout << sft << '\n'; // debug
        
        // 缩放并存储
        int8_t* out = A8i + col * lda8i;
        for (size_t i = 0; i < k; ++i) {
            const int64_t q = static_cast<int64_t>(std::scalbn(col_ptr[i], sft));
            
            out[i] = static_cast<int8_t>(q);
            
            for (size_t j = 1; j < num_moduli; ++j) {
                const int p = table::moduli_i[j - 1].x;
                int r = static_cast<int>(q % p);
                if (r < 0) r += p;
                out[j * incA8i + i] = static_cast<int8_t>(r);

                if(r < 0){ // debug
                    std::cout << "r = " << r << '\n';
                }
            }
        }
    }
}

// ============================================================================
// 主函数：完整匹配 CUDA 的 scaling_launch
// ============================================================================

void scaling_launch_cpu(
    CublasOperation op_A,
    CublasOperation op_B,
    size_t m,
    size_t n,
    size_t k,
    size_t num_moduli,
    const double* A,
    size_t lda,
    int8_t* A8i,
    size_t lda8i,
    size_t incA8i,
    int16_t* sftA,
    const double* B,
    size_t ldb,
    int8_t* B8i,
    size_t ldb8i,
    size_t incB8i,
    int16_t* sftB,
    float log2P,
    bool skip_scalA,
    bool skip_scalB
) {
    // 处理 A 矩阵
    if (!skip_scalA) {
        if (op_A == CublasOperation::N) {
            // ~~A 不转置：m×k → 转置后 k×m~~
            compute_sftA_cpu(m, k, A, lda, sftA, log2P);
            scalingA_cpu(m, k, num_moduli, A, lda, A8i, lda8i, incA8i, sftA);
        } else {
            // A 转置：k×m → 保持 k×m
            // 使用类似 scalingB 的逻辑，按列处理
            scalingB_no_transpose_cpu(k, m, num_moduli, A, lda, A8i, lda8i, incA8i, sftA, log2P);
        }
    }

    // 处理 B 矩阵
    if (!skip_scalB) {
        if (op_B == CublasOperation::N) {
            // B 不转置：k×n → k×n
            scalingB_no_transpose_cpu(k, n, num_moduli, B, ldb, B8i, ldb8i, incB8i, sftB, log2P);
        } else {
            // B 转置：n×k → 转置后 k×n
            compute_sftA_cpu(n, k, B, ldb, sftB, log2P);
            scalingA_cpu(n, k, num_moduli, B, ldb, B8i, ldb8i, incB8i, sftB);
        }
    }
}

// ============================================================================
// 兼容旧接口（默认参数）
// ============================================================================

void scaling_fast_fp64(
    size_t m,
    size_t n,
    size_t k,
    unsigned num_moduli,
    const double* A,
    size_t lda,
    int8_t* A8i,
    size_t lda8i,
    size_t incA8i,
    int16_t* sftA,
    const double* B,
    size_t ldb,
    int8_t* B8i,
    size_t ldb8i,
    size_t incB8i,
    int16_t* sftB
) {
    const unsigned table_idx = num_moduli-2;
    const float log2P = table::fast::log2P[table_idx];
    // 默认：A 不转置，B 不转置，都不跳过
    scaling_launch_cpu(
        CublasOperation::N,
        CublasOperation::N,
        m, n, k,
        num_moduli,
        A, lda, A8i, lda8i, incA8i, sftA,
        B, ldb, B8i, ldb8i, incB8i, sftB,
        log2P,
        false,  // skip_scalA
        false  // skip_scalB
    );
}

} // namespace fast
} // namespace cpu
} // namespace oz2