#pragma once

#include <cstddef>
#include <vector>
#include <stdexcept>

namespace gemmul8 {

/**
 * @brief Return required workspace size in bytes.
 *
 * Phase 0: stub implementation.
 */
template <bool is_Complex = false>
inline std::size_t workSize(
    std::size_t /* m */,
    std::size_t /* n */,
    std::size_t /* k */,
    unsigned    /* num_moduli */,
    bool        /* enable_skip_scalA */ = false,
    bool        /* enable_skip_scalB */ = false,
    std::size_t* /* workSizeA */ = nullptr,
    std::size_t* /* workSizeB */ = nullptr
) {
    throw std::runtime_error("gemmul8::workSize not implemented (Phase 0)");
}

/**
 * @brief GEMM emulation interface (CPU/Metal later).
 *
 * Phase 0: stub implementation.
 */
template <typename T>
inline std::vector<double> gemm(
    const std::size_t /* m */,
    const std::size_t /* n */,
    const std::size_t /* k */,
    const T*          /* alpha */,
    const T*          /* A */,
    std::size_t       /* lda */,
    const T*          /* B */,
    std::size_t       /* ldb */,
    const T*          /* beta */,
    T*                /* C */,
    std::size_t       /* ldc */,
    unsigned          /* num_moduli */,
    bool              /* fastmode */,
    void*             /* work */
) {
    throw std::runtime_error("gemmul8::gemm not implemented (Phase 0)");
}

} // namespace gemmul8
