#pragma once
#include <cmath>
#include <cstddef>
#include <random>

namespace makemat {

enum class MatrixType {
    RANDOM,
    HILBERT
};

// ------------------------------------------------------------
// CPU version of randmat from Ozaki Scheme II repository
// Row-major matrix
//
// A[i*n + j] = (rand - 0.5) * exp(randn * phi)
// ------------------------------------------------------------

inline void randmat(
    size_t m,
    size_t n,
    float* const A,
    float phi,
    const unsigned long long seed)
{
    std::mt19937_64 rng(seed);

    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    const size_t size = m * n;

    for (size_t i = 0; i < size; ++i)
    {
        float rand  = uniform(rng);
        float randn = normal(rng);

        A[i] = (rand - 0.5f) * std::exp(randn * phi);
    }
}

inline void randmat(
    size_t m,
    size_t n,
    double* const A,
    double phi,
    const unsigned long long seed)
{
    std::mt19937_64 rng(seed);

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::normal_distribution<double> normal(0.0, 1.0);

    const size_t size = m * n;

    for (size_t i = 0; i < size; ++i)
    {
        double rand  = uniform(rng);
        double randn = normal(rng);

        A[i] = (rand - 0.5) * std::exp(randn * phi);
    }
}

template<typename T>
inline void generate_matrix(
    size_t m, size_t n,
    T* A,
    MatrixType type,
    double phi,
    uint64_t seed)
{
    if (type == MatrixType::RANDOM) {
        randmat(m, n, A, phi, seed);
    }
    else if (type == MatrixType::HILBERT) {
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                A[i*n + j] = 1.0 / (i + j + 1);
            }
        }
    }
}


} // namespace makemat