#include <cstddef>
#include <cassert>

// #if defined(USE_ACCELERATE)
//     #include <Accelerate/Accelerate.h>
// #elif defined(USE_BLAS)
//     extern "C" {
//         #include <cblas.h>
//     }
// #else
//     #error "BLAS backend not enabled (USE_ACCELERATE or USE_BLAS)"
// #endif

#ifdef __APPLE__
    #include <Accelerate/Accelerate.h>
#else
    #include <cblas.h>
#endif

namespace oz2 {
namespace cpu {

//======================================================
// FP64 BLAS baseline (column-major)
//
// C := alpha * A * B + beta * C
//
// This is the numerical reference for:
//   - correctness validation
//   - performance upper bound
//======================================================

void gemm_dgemm_baseline(
    size_t m, size_t n, size_t k,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double* C, size_t ldc,
    double alpha,
    double beta
) {
    assert(A && B && C);
    assert(lda >= m);
    assert(ldb >= k);
    assert(ldc >= m);

#if defined(USE_ACCELERATE)

    // --------------------------------------------------
    // Apple Accelerate (BLAS)
    // --------------------------------------------------
    cblas_dgemm(
        //CblasColMajor,
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        alpha,
        A, static_cast<int>(lda),
        B, static_cast<int>(ldb),
        beta,
        C, static_cast<int>(ldc)
    );

#elif defined(USE_BLAS)

    // --------------------------------------------------
    // Generic CBLAS
    // --------------------------------------------------
    cblas_dgemm(
        CblasColMajor,
        CblasNoTrans,
        CblasNoTrans,
        (int)m, (int)n, (int)k,
        alpha,
        A, (int)lda,
        B, (int)ldb,
        beta,
        C, (int)ldc
    );

#endif
}

} // namespace cpu
} // namespace oz2
