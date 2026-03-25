#include <cstddef>
#include <cstdint>

void gemm_int8_neon(
    int M, int N, int K,
    const int8_t* A,
    const int8_t* B,
    int32_t* C
);