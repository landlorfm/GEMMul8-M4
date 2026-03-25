#pragma once
#ifndef OZ2_CPU_CONV32I_2_8I_HPP
#define OZ2_CPU_CONV32I_2_8I_HPP

#include <cstddef>
#include <cstdint>

namespace oz2 {
namespace cpu {

void conv32i_2_8i_cpu(
    size_t mod_idx,
    size_t sizeC,
    const int32_t* C32i,
    int8_t* C8i
);

} // namespace cpu
} // namespace oz2

#endif // OZ2_CPU_CONV32I_2_8I_HPP
