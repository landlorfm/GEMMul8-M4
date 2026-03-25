#pragma once
#include <vector>
#include <cstddef>
#include <cstdint>

namespace oz2 {
namespace cpu {

// enum class GemmBackend {
//     SCALAR,
//     CBLAS,
//     SME,
//     SME_PREPACK_B,
// };

enum class GemmBackend {
    SCALAR,
    NEON,
    SME,
    SME_PREPACK_B
};

// =============================================================================
// gemm_os2_fp64_final
// =============================================================================
void gemm_os2_fp64_final(
    size_t m, size_t n, size_t k,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double* C, size_t ldc,
    unsigned num_moduli,
    double alpha, double beta,
    bool fastmode,
    bool parallel_part1 = true,          // 是否启用 Part1 并行
    GemmBackend backend = GemmBackend::SME,
    // B 预打包缓存（SME_PREPACK_B 用）
    std::vector<int8_t>* cached_B_packed = nullptr,
    bool* B_cache_valid = nullptr
);

}
}