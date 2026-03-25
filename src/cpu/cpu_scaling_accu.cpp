#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstddef>
#include <cfenv>
#include <iostream> // debug

#include "../../include/common/table.hpp"
#include "../../include/common/ozaki_traits.hpp"
#include "../../include/common/ozaki_math.hpp"
#include "../../include/cpu/cpu_scaling_fast.hpp"


namespace oz2 {
namespace cpu {
namespace accu {

static inline int16_t compute_sft(int amax, const float log2P){
    const float log2amax = log2f( int2float_rn(amax));
    return float2int_rd( fmaf_rd(-CUDA_HALF_MAGIC, log2amax, log2P));
}


//======================================================
// 按列计算初始 sft 值
//======================================================
static void compute_sftB8i_extract_cpu(
    size_t k, 
    size_t n,
    const double* B,
    size_t ldb,
    int16_t* sftB
) {
    for(size_t col = 0; col < n; ++col) {
        const double* col_ptr = B + col;
        auto stats = compute_col_stats(k, col_ptr, ldb);

        sftB[col] = 5 - Tilogb_double(stats.amax);
        //std::cout << sftB[col] << '\n';
    }
}


//======================================================
//  按列提取高 7 bit 并转置存到 X8i
//  输入： k x n 矩阵 B
//  输出： n x k 矩阵 B8i
//======================================================
static void extract_B8i_cpu(
    size_t k,
    size_t n,
    const double* B,   size_t ldb,
    int8_t* B8i, size_t ldb8i,
    int16_t* sftB
) {
    for(size_t row_out = 0; row_out < n; ++row_out){

        for(size_t col_out = 0; col_out < k; col_out++){
            const double Btmp = B[col_out * ldb + row_out];
            const int16_t sft = (row_out < n) ? sftB[row_out] : 0;

            int8_t val = double2int_8i(Btmp, sft);

            B8i[row_out * ldb8i + col_out] = val;
        }
    }

}

//======================================================
//  按行计算初始sft后，提取高 7 bit 不转置存到 X8i
//  输入： m x k 矩阵 A
//  输出： m x k 矩阵 A8i
//======================================================
static void extract_A8i_no_transpose_cpu(
    size_t m,
    size_t k,
    const double* A,
    size_t lda,
    int8_t* A8i,
    size_t lda8i,
    int16_t* sftA
){
    // 按行计算初始 sft
    for(size_t row = 0; row < m; ++row){
        const double* row_ptr = A + row * lda;
        auto stats = compute_row_stats(k, row_ptr, lda);

        sftA[row] = 5 - Tilogb_double(stats.amax);
        //std::cout << sftA[row] << '\n';
    }

    // 提取前 7 bit， 不转置存储到输出矩阵
    for(size_t row_out = 0; row_out < m; ++row_out){
        for(size_t col_out = 0; col_out < k; col_out++){
            const double Atmp = A[row_out * lda + col_out];
            const int16_t sft = (row_out < m) ? sftA[row_out] : 0;

            int8_t val = double2int_8i(Atmp, sft);

            A8i[row_out * lda8i + col_out] = val;
        }
    }
}



// ============================================================================
// 按行调整 sft 值（对应 compute_sft_rowwise_kernel）
// ============================================================================
static void compute_sft_rowwise_cpu(
    size_t m,
    size_t n,
    int32_t* C32i,
    size_t ldc32i,
    int16_t* sft,
    float log2P
) {
    for (size_t row = 0; row < m; ++row) {
        // 查找行最大值
        int amax = find_max_rowwise(m, n, row, C32i, ldc32i);
        
        // 计算调整值并累加
        int16_t sft_tmp = sft[row];
        sft_tmp += compute_sft(amax, log2P);
        // std::cout << compute_sft(amax, log2P) << '\n';
        // std::cout << "sft_tmp " << sft_tmp << '\n';

        sft[row] = -sft_tmp;
    }
}

// ============================================================================
// 按列调整 sft 值（对应 compute_sft_colwise_kernel）
// ============================================================================
static void compute_sft_colwise_cpu(
    size_t m,
    size_t n,
    int32_t* C32i,
    size_t ldc32i,
    int16_t* sft,
    float log2P
) {    
    for (size_t col = 0; col < n; ++col) {
        // 查找列最大值
        int amax = find_max_colwise(m, C32i, col, ldc32i);
        
        // 计算调整值并累加
        int16_t sft_tmp = sft[col];
        sft_tmp += compute_sft(amax, log2P);
        // std::cout << compute_sft(amax, log2P) << '\n';
        // std::cout << "sft_tmp " << sft_tmp << '\n';

        sft[col] = -sft_tmp;
        // if(col < 5){
        //     std::cout << sft_tmp << '\n';
        // }
    }
}


// ============================================================================
// scalingA_no_transpose_cpu: 保持维度不变，根据已有sft按行缩放
// 行主序版本：按行缩放，不转置存入输出矩阵
// ============================================================================
template <int ITER>
void scalingA_no_transpose_cpu( // static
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

        const int16_t sft = -sftA[row];
        const double* row_ptr = A + row * lda;
        int8_t* out = A8i + row * lda8i;
        
        // 遍历该行的每一列
        for (size_t col = 0; col < k; ++col) {
            const double v = row_ptr[col];
            
            //std::cout << sft << '\n'; // debug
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



//======================================================
// 8i Launcher
//======================================================
void extract_8i_launch (
    CublasOperation op_A,
    CublasOperation op_B,
    size_t m,
    size_t n,
    size_t k,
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
    bool skip_scalA,
    bool skip_scalB
) {
    // 处理 A 矩阵
    if(!skip_scalA){
        if(op_A == CublasOperation::N){
            // A 不转置：m×k → mxk 按行计算sft并按行缩放
            extract_A8i_no_transpose_cpu(m, k, A, lda, A8i, lda8i, sftA);
        } else{ // 当前 kxm 需转置为 mxk
            compute_sftB8i_extract_cpu(k, m, A, lda, sftA);
            extract_B8i_cpu(k, m, A, lda, A8i, lda8i, sftA);
        }
    }

    // 处理 B 矩阵
    if(!skip_scalB){
        if(op_B == CublasOperation::N){
            // B 需转置：k×n → nxk
            compute_sftB8i_extract_cpu(k, n, B, ldb, sftB);
            extract_B8i_cpu(k, n, B, ldb, B8i, ldb8i, sftB);
        } else{
            // B 不转置：n×k → nxk 按行计算sft并按行缩放
            extract_A8i_no_transpose_cpu(n, k, B, ldb, B8i, ldb8i, sftB);
        }
    }
}

//======================================================
// 矩阵乘法：C32i = A8i_high^T * B8i_high
// 注意：A8i_high 是 m×k，B8i_high 是 n×k（转置后的）
//======================================================
static void compute_C32i_matmul(
    size_t m,
    size_t n,
    size_t k,
    const int8_t* A8i_high,
    size_t lda8i,
    const int8_t* B8i_high,
    size_t ldb8i,
    int32_t* C32i,
    size_t ldc32i
) {
    // 清零 C32i
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            C32i[i * ldc32i + j] = 0;
        }
    }
    
    // 矩阵乘法：C = A^T * B
    // 由于 B8i_high 已经转置为 n×k，所以直接计算
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            int32_t sum = 0;
            for (size_t l = 0; l < k; ++l) {
                // A^T[i, l] = A[l, i]
                // B[j, l] 直接访问
                int8_t a_val = A8i_high[i * lda8i + l];
                int8_t b_val = B8i_high[j * ldb8i + l];
                sum += static_cast<int32_t>(a_val) * static_cast<int32_t>(b_val);
            }
            C32i[i * ldc32i + j] = sum;
        }
    }
}


//======================================================
// Launcher
//======================================================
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
    int32_t* C32i,                // tmp (ldc32i * n)
    const size_t ldc32i,          // ((m + 15) >> 4) << 4
    float log2P,
    bool skip_scalA,
    bool skip_scalB
) {

    // 处理 A 矩阵
    if (!skip_scalA) {
        if (op_A == CublasOperation::N) {
            // A 不转置：m×k → mxk 按行计算sft并按行缩放
            compute_sft_rowwise_cpu(m, n, C32i, ldc32i, sftA, log2P);
            scalingA_no_transpose_cpu<ITER>(m, k, num_moduli, A, lda, A8i, lda8i, incA8i, sftA, log2P); // 根据已有的sft按行缩放，不转置存储
        } else {
            // A 转置：k×m → 转置后 mxk
            compute_sft_rowwise_cpu(m, n, C32i, ldc32i, sftA, log2P); // 按列计算sft
            oz2::cpu::fast::scalingB_cpu<ITER>(k, m, num_moduli, A, lda, A8i, lda8i, incA8i, sftA); // 按列缩放后转置存储
        }
    }

    // 处理 B 矩阵
    if (!skip_scalB) {
        if (op_B == CublasOperation::N) { 
            // B 转置：kxn → 转置后 nxk
            compute_sft_colwise_cpu(m, n, C32i, ldc32i, sftB, log2P); // 按列计算 sft 
            oz2::cpu::fast::scalingB_cpu<ITER>(k, n, num_moduli, B, ldb, B8i, ldb8i, incB8i, sftB); // 按列缩放后转置存储，则原B的列变为B的行
            
        } else {
            // B 不转置：n×k → n×k,  使用类似 scalingA 的逻辑，按行处理
            compute_sft_colwise_cpu(m, n, C32i, ldc32i, sftB, log2P);
            scalingA_no_transpose_cpu<ITER>(n, k, num_moduli, B, ldb, B8i, ldb8i, incB8i, sftB, log2P);
        }
    }
}


//======================================================
// 兼容旧接口（默认op_A=N, op_B=N）
//======================================================
void scaling_accu_fp64(
    const CublasOperation op_A, 
    const CublasOperation op_B, 
    const size_t m,               // Number of rows of C
    const size_t n,               // Number of columns of C
    const size_t k,               // Inner dimension
    const unsigned num_moduli,    // #moduli
    const double *const A,        // input
    const size_t lda,             // leading dimension
    int8_t* A8i,                // output (lda8i * m)
    int8_t* A8i_high,           // work/output (lda8i * (m+pad))
    const size_t lda8i,           // leading dimension
    const size_t incA8i,          // increment between the A8i
    int16_t* sftA,                // exponent of shift values for rows of A
    const double *const B,             // input
    const size_t ldb,             // leading dimension
    int8_t* B8i,                  // output (ldb8i * n)
    int8_t* B8i_high,             // work/output (lda8i * n)
    const size_t ldb8i,           // leading dimension
    const size_t incB8i,          // increment between the B8i
    int16_t* sftB,                // exponent of shift values for cols of B
    int32_t* C32i,                // tmp (ldc32i * n)
    const size_t ldc32i,          // ((m + 15) >> 4) << 4
    const unsigned table_idx,
    const bool skip_scalA,        // false (unskip scaling_A) or true (skip scaling_A)
    const bool skip_scalB         // false (unskip scaling_B) or true (skip scaling_B)
){
    // 提取高7位，得到初始 sft 值和A8i，B8i
    extract_8i_launch(
        op_A, op_B, m, n, k,
        A, lda, A8i_high, lda8i, incA8i, sftA,
        B, ldb, B8i_high, ldb8i, incB8i, sftB,
        skip_scalA, skip_scalB
    );

        // 矩阵乘得 C32i = A8i_high^T * B8i_high
    // 注意：A8i_high 是 m×k，B8i_high 是 n×k（转置后）
    compute_C32i_matmul(m, n, k, A8i_high, lda8i, B8i_high, ldb8i, C32i, ldc32i);




    // 获取 log2P 参数
    const float log2P = table::accu::log2P[table_idx];


    if (num_moduli <= threshold<double>::iter1) {
        scaling_launch_cpu<1>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            C32i, ldc32i,
            log2P, skip_scalA, skip_scalB
        );
    } else if (num_moduli <= threshold<double>::iter2) {
        scaling_launch_cpu<2>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            C32i, ldc32i,
            log2P, skip_scalA, skip_scalB
        );
    } else if (num_moduli <= threshold<double>::iter3) {
        scaling_launch_cpu<3>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            C32i, ldc32i,
            log2P, skip_scalA, skip_scalB
        );
    }
    else{
        scaling_launch_cpu<4>(
            op_A, op_B, m, n, k, num_moduli,
            A, lda, A8i, lda8i, incA8i, sftA,
            B, ldb, B8i, ldb8i, incB8i, sftB,
            C32i, ldc32i,
            log2P, skip_scalA, skip_scalB
        );
    }


}


} // namespace accu
} // namespace cpu
} // namespace oz2