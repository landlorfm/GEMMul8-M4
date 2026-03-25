#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cfenv>
#include <algorithm>
#include <bit>
#include <iostream> // debug

#include "../../include/common/table.hpp"
#include "../../include/common/ozaki_traits.hpp"
#include "../../include/common/ozaki_math.hpp"

namespace oz2 {
namespace cpu {
namespace fast {


// ============================================================================
// 辅助函数（之前已实现）
// ============================================================================
//迁移到了common/ozaki_math.hpp


//static inline 
int16_t compute_sft_fp64_exact(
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
        const double* col_ptr = B + col;
        auto stats = compute_col_stats(k, col_ptr, ldb);
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftB[col] = -sft;
        // if(col < 5){
        //     std::cout << sft << ' '; // debug
        // }
    }
    // std::cout << '\n';
}

// ============================================================================
// scalingB_cpu: 转置并按列缩放（k×n → n×k）
// 输入B: k×n矩阵，行主序存储
// 输出B8i: n×k矩阵，行主序存储（转置后） static 
// ============================================================================
template <int ITER>
void scalingB_cpu(
    size_t k,
    size_t n,
    size_t num_moduli,
    const double* B,
    size_t ldb,
    int8_t* B8i,
    size_t ldb8i,
    size_t incB8i,
    const int16_t* sftB
) {
    // 行主序：外层循环遍历输出矩阵的行（n）
    for (size_t row_out = 0; row_out < n; ++row_out) {
        // 使用对应列的缩放因子（按列缩放）
        // 注意：row_out对应原矩阵的列索引
        const int16_t sft = -sftB[row_out];
        
        // 内层循环遍历输出矩阵的列（k）
        for (size_t col_out = 0; col_out < k; ++col_out) {
            // 转置：输出矩阵的(row_out, col_out)对应输入矩阵的(col_out, row_out)
            // 输入矩阵行主序：B[input_row * ldb + input_col]
            const double v = B[col_out * ldb + row_out];
            
            //const int64_t q = static_cast<int64_t>(std::scalbn(v, sft));
            double q = double2int_fp(v, sft);
            // if(row_out < 5 && col_out < 5){
            //     std::cout << "v = " << v << ", "<< "q = " << q << '\n';
            // }
            
            
            // 输出矩阵行主序：B8i[row_out * ldb8i + col_out]
            int8_t* out = B8i + row_out * ldb8i + col_out;
            
            // mod 256
            //out[0] = static_cast<int8_t>(q);
            out[0] = mod_8i_256<ITER>(q);
            
            // 其他模数
            for (size_t j = 1; j < num_moduli; ++j) {
                auto val = table::readtab(j - 1); // j - 1对应数组存储时的索引下标
                int8_t r = mod_8i<ITER>(q, val);
                out[j * incB8i] = r;

                // if(r < 0){ // debug
                //     std::cout << "r = " << r << '\n';
                // }
            }
        }
    }
}


// ============================================================================
// scalingA_no_transpose_cpu: 保持维度不变，按行计算sft且按行缩放
// 行主序版本：按行计算sft，按行缩放，不转置存入输出矩阵
// ============================================================================
template <int ITER>
static void scalingA_no_transpose_cpu( // static
    size_t m,           // 行数
    size_t k,           // 列数
    size_t num_moduli,
    const double* A,    // 输入矩阵，行主序存储
    size_t lda,         // 输入矩阵的列数（行主序）
    int8_t* A8i,        // 输出矩阵，行主序存储
    size_t lda8i,       // 输出矩阵的列数（行主序）
    size_t incA8i,      // 模数之间的偏移量
    int16_t* sftA,      // 每行的缩放因子
    float log2P
) {
    // 每行独立处理
    for (size_t row = 0; row < m; ++row) {
        // 在行主序中，一行元素是连续存储的
        const double* row_ptr = A + row * lda;
        
        // 计算该行的 amax 和 vecnrm
        auto stats = compute_row_stats(k, row_ptr, lda);
        int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
        sftA[row] = -sft;
        // if(row < 5){
        //     std::cout << sft << ' '; // debug
        // }
        
        
        // 缩放并存储，保持维度不变
        // 输出矩阵同样是行主序，所以第row行第col列元素位于 A8i[row * lda8i + col]
        int8_t* out = A8i + row * lda8i;
        
        // 遍历该行的每一列
        for (size_t col = 0; col < k; ++col) {
            const double v = row_ptr[col];
            //const int64_t q = static_cast<int64_t>(std::scalbn(v, sft));
            double q = double2int_fp(v, sft);
            //std::cout << "q = " << q;
            
            // 存储到输出矩阵的对应位置, mod 256
            out[col] = mod_8i_256<ITER>(q);
            
            // 其他模数
            for (size_t j = 1; j < num_moduli; ++j) {
                auto val = table::readtab(j - 1);
                int8_t r = mod_8i<ITER>(q, val);
                out[j * incA8i + col] = r;
            }
        }
    }
}

// ============================================================================
// 主函数：完整匹配 CUDA 的 scaling_launch
// ============================================================================
template <int ITER>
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
            // A 不转置：m×k → mxk 按行计算sft并按行缩放
            scalingA_no_transpose_cpu<ITER>(m, k, num_moduli, A, lda, A8i, lda8i, incA8i, sftA, log2P);
        } else {
            // A 转置：k×m → 转置后 mxk
            compute_sftB_cpu(k, m, A, lda, sftA, log2P); // 按列计算sft
            scalingB_cpu<ITER>(k, m, num_moduli, A, lda, A8i, lda8i, incA8i, sftA); // 按列缩放后转置存储
        }
    }

    // 处理 B 矩阵
    if (!skip_scalB) {
        if (op_B == CublasOperation::N) { // 为N则需要得到转置后的B8i，方便矩阵乘时利用局部性
            // B 转置：kxn → 转置后 nxk
            compute_sftB_cpu(k, n, B, ldb, sftB, log2P); // 按列计算 sft 
            scalingB_cpu<ITER>(k, n, num_moduli, B, ldb, B8i, ldb8i, incB8i, sftB); // 按列缩放后转置存储，则原B的列变为B的行
            
        } else {
            // B 不转置：n×k → n×k,  使用类似 scalingA 的逻辑，按行处理
            scalingA_no_transpose_cpu<ITER>(n, k, num_moduli, B, ldb, B8i, ldb8i, incB8i, sftB, log2P);
        }
    }
}

// ============================================================================
// 兼容旧接口（默认参数）
// ============================================================================
void scaling_fast_fp64(
    const CublasOperation op_A,
    const CublasOperation op_B,
    const size_t m,
    const size_t n,
    const size_t k,
    const unsigned num_moduli,
    const double* A,
    const size_t lda,
    int8_t* A8i,
    const size_t lda8i,
    const size_t incA8i,
    int16_t* sftA,
    const double* B,
    const size_t ldb,
    int8_t* B8i,
    const size_t ldb8i,
    const size_t incB8i,
    int16_t* sftB,
    const unsigned table_idx,     // index for table
    const bool skip_scalA,        // false (unskip scaling_A) or true (skip scaling_A)
    const bool skip_scalB         // false (unskip scaling_B) or true (skip scaling_B)
) {
    const float log2P = table::fast::log2P[table_idx];

    if (num_moduli <= threshold<double>::iter1) {
        scaling_launch_cpu<1>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            log2P, skip_scalA, skip_scalB
        );
    }else if (num_moduli <= threshold<double>::iter2) {
        scaling_launch_cpu<2>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            log2P, skip_scalA, skip_scalB
        );
    } else if (num_moduli <= threshold<double>::iter3) {
        scaling_launch_cpu<3>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            log2P, skip_scalA, skip_scalB
        );
    }
    else{
        scaling_launch_cpu<4>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            log2P, skip_scalA, skip_scalB
        );
    }

}

} // namespace fast
} // namespace cpu
} // namespace oz2




// // ============================================================================
// // compute_sftA_cpu: 按行计算 sft（对应 compute_sftA_kernel）
// // ============================================================================
// static void compute_sftA_cpu(
//     size_t m,
//     size_t k,
//     const double* A,
//     size_t lda,
//     int16_t* sftA,
//     float log2P
// ) {
//     for (size_t row = 0; row < m; ++row) {
//         const double* row_ptr = A + row * lda;
//         auto stats = compute_row_stats(k, row_ptr, lda);
        
//         int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
//         sftA[row] = -sft;  // 注意：CUDA 存储的是 -sft
//         std::cout << sft << '\n'; // debug
//     }
// }



// // ============================================================================
// // scalingA_cpu: 转置并缩放（m×k → k×m），行主序版本
// // 输入A: m×k矩阵，行主序存储
// // 输出A8i: k×m矩阵，行主序存储（转置后）
// // ============================================================================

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
//     // 行主序：外层循环遍历输出矩阵的行（k）
//     for (size_t row_out = 0; row_out < k; ++row_out) {
//         // 内层循环遍历输出矩阵的列（m）
//         for (size_t col_out = 0; col_out < m; ++col_out) {
//             // 转置：输出矩阵的(row_out, col_out)对应输入矩阵的(col_out, row_out)
//             // 输入矩阵行主序：A[input_row * lda + input_col]
//             const double v = A[col_out * lda + row_out];
            
//             // 使用对应行的缩放因子（按行缩放）
//             const int16_t sft = -sftA[col_out];  // 注意：col_out对应原矩阵的行索引
            
//             //const int64_t q = static_cast<int64_t>(std::scalbn(v, sft));
//             double q = double2int_fp(v, sft);
            
//             // 输出矩阵行主序：A8i[row_out * lda8i + col_out]
//             int8_t* out = A8i + row_out * lda8i + col_out;
            
//             // mod 256
//             //out[0] = static_cast<int8_t>(q);
//             out[0] = mod_8i_256(q);
            
//             // 其他模数
//             for (size_t j = 1; j < num_moduli; ++j) {
//                 auto val = table::readtab(j - 1);
//                 int8_t r = mod_8i(q, val);
//                 out[j * incA8i] = r;
                
//                 // if(r < 0){ // debug
//                 //     std::cout << "r = " << r << '\n';
//                 // }
//             }
//         }
//     }
// }


// // ============================================================================
// // scalingB_no_transpose_cpu: 保持维度不变（对应 CUDA 的 scalingB_kernel）
// // 行主序版本：按列计算sft，按列缩放，不转置存入输出矩阵
// // ============================================================================
// static void scalingB_no_transpose_cpu(
//     size_t k,           // 行数
//     size_t m,           // 列数
//     size_t num_moduli,
//     const double* A,    // 输入矩阵，行主序存储
//     size_t lda,         // 输入矩阵的列数（行主序）
//     int8_t* A8i,        // 输出矩阵，行主序存储
//     size_t lda8i,       // 输出矩阵的列数（行主序）
//     size_t incA8i,      // 模数之间的偏移量
//     int16_t* sftA,      // 每列的缩放因子
//     float log2P
// ) {
//     // 每列独立处理
//     for (size_t col = 0; col < m; ++col) {
//         // 在行主序中，一列元素不是连续的，需要跨行访问
//         // 第col列的第row行元素位于 A[row * lda + col]
        
//         // 计算该列的 amax 和 vecnrm
//         auto stats = compute_col_stats(k, A + col, lda); // 列指针和列数
        
//         int16_t sft = compute_sft_fp64_exact(stats.amax, stats.vecnrm, log2P);
//         sftA[col] = -sft;
//         std::cout << sft << '\n'; // debug
        
//         // 缩放并存储，保持维度不变
//         // 输出矩阵同样是行主序，所以第col列第row行元素位于 A8i[row * lda8i + col]
//         for (size_t row = 0; row < k; ++row) {
//             // 输入矩阵行主序访问
//             const double v = A[row * lda + col];
            
//             //const int64_t q = static_cast<int64_t>(std::scalbn(v, sft));
//             double q = double2int_fp(v, sft);
            
//             // 输出矩阵行主序访问
//             int8_t* out = A8i + row * lda8i + col;
            
//             // mod 256
//             //out[0] = static_cast<int8_t>(q);
//             out[0] = mod_8i_256(q);
            
//             // 其他模数
//             for (size_t j = 1; j < num_moduli; ++j) {
//                 // const int p = table::moduli_i[j - 1].x;
//                 // int r = static_cast<int>(q % p);
//                 // if (r < 0) r += p;
//                 // out[j * incA8i] = static_cast<int8_t>(r);

//                 auto val = table::readtab(j - 1);
//                 int8_t r = mod_8i(q, val);
//                 out[j * incA8i] = r;
                
//                 // if(r < 0){ // debug
//                 //     std::cout << "r = " << r << '\n';
//                 // }
//             }
//         }
//     }
// }

