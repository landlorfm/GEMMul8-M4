#pragma once
#ifndef OZ2_CPU_INVERSE_SCALING_HPP
#define OZ2_CPU_INVERSE_SCALING_HPP

#include <cstddef>
#include <cstdint>

namespace oz2 {
namespace cpu {

void inverse_scaling_fp64(
    bool P_is_double,
    unsigned num_moduli,
    size_t m,
    size_t n,
    const int8_t* C8i,
    size_t ldc8i,
    size_t incC8i,
    double* C,
    size_t ldc,
    const int16_t* sftA,
    const int16_t* sftB,
    double alpha,
    double beta
);

} // namespace cpu
} // namespace oz2

#endif // OZ2_CPU_INVERSE_SCALING_HPP
