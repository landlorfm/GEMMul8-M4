#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>

namespace eval {

struct ErrorMetrics {
    double max_abs_error;
    double max_rel_error;
    double l2_error;
};

// ------------------------------------------------------------
// double-double arithmetic
// ------------------------------------------------------------

namespace dd {

inline void two_sum(const double a, const double b, double &c, double &d)
{
    c = a + b;
    double s = c - a;
    double t = b - s;
    double u = c - s;
    d = (a - u) + t;
}

inline void two_sub(const double a, const double b, double &c, double &d)
{
    c = a - b;
    double s = c - a;
    double t = b + s;
    double u = c - s;
    d = (a - u) - t;
}

inline void fast_two_sum(const double a, const double b, double &c, double &d)
{
    c = a + b;
    d = (a - c) + b;
}

inline void two_prod(const double a, const double b, double &c, double &d)
{
    c = a * b;
    d = std::fma(a, b, -c);
}

inline void add(
    const double a1,
    const double a2,
    const double b1,
    const double b2,
    double &c1,
    double &c2)
{
    dd::two_sum(a1, b1, c1, c2);
    c2 += a2;
    c2 += b2;
    dd::fast_two_sum(c1, c2, c1, c2);
}

inline void sub(
    const double a1,
    const double a2,
    const double b1,
    const double b2,
    double &c1,
    double &c2)
{
    dd::two_sub(a1, b1, c1, c2);
    c2 += a2;
    c2 -= b2;
    dd::fast_two_sum(c1, c2, c1, c2);
}

inline void mul(
    const double a1,
    const double a2,
    const double b1,
    const double b2,
    double &c1,
    double &c2)
{
    dd::two_prod(a1, b1, c1, c2);
    c2 = std::fma(a2, b1, std::fma(a1, b2, c2));
    dd::fast_two_sum(c1, c2, c1, c2);
}

} // namespace dd

// ------------------------------------------------------------
// Double-double GEMM reference
// ------------------------------------------------------------

inline void simple_gemm(
    size_t m,
    size_t p,
    size_t n,
    double* A,
    double* B,
    double* C1,
    double* C2)
{
    constexpr size_t block_size = 64;

#pragma omp parallel for
    for (size_t i = 0; i < m * p; i++)
    {
        C1[i] = 0.0;
        C2[i] = 0.0;
    }

#pragma omp parallel
    {
        std::vector<double> C1_local(m * p, 0.0);
        std::vector<double> C2_local(m * p, 0.0);

#pragma omp for collapse(2) schedule(static)
        for (size_t ii = 0; ii < m; ii += block_size)
        {
            for (size_t jj = 0; jj < p; jj += block_size)
            {
                for (size_t kk = 0; kk < n; kk += block_size)
                {
                    for (size_t i = ii; i < std::min(ii + block_size, m); i++)
                    {
                        for (size_t j = jj; j < std::min(jj + block_size, p); j++)
                        {
                            double sum1 = 0.0;
                            double sum2 = 0.0;

                            for (size_t k = kk; k < std::min(kk + block_size, n); k++)
                            {
                                double ab1, ab2;

                                dd::mul(
                                    A[i * n + k], 0.0,
                                    B[k * p + j], 0.0,
                                    ab1, ab2);

                                dd::add(
                                    ab1, ab2,
                                    sum1, sum2,
                                    sum1, sum2);
                            }

                            dd::add(
                                C1_local[i * p + j],
                                C2_local[i * p + j],
                                sum1,
                                sum2,
                                C1_local[i * p + j],
                                C2_local[i * p + j]);
                        }
                    }
                }
            }
        }

#pragma omp critical
        {
            for (size_t i = 0; i < m * p; i++)
            {
                dd::add(
                    C1[i], C2[i],
                    C1_local[i], C2_local[i],
                    C1[i], C2[i]);
            }
        }
    }
}

inline ErrorMetrics compute_error(
    size_t m, size_t n,
    const double* ref,   // C1 + C2
    const double* test)
{
    double max_abs = 0.0;
    double max_rel = 0.0;
    double l2 = 0.0;

    for (size_t i = 0; i < m*n; ++i) {
        double abs_err = std::abs(ref[i] - test[i]);
        double rel_err = abs_err / (std::abs(ref[i]) + 1e-30);

        max_abs = std::max(max_abs, abs_err);
        max_rel = std::max(max_rel, rel_err);
        l2 += abs_err * abs_err;
    }

    return {max_abs, max_rel, std::sqrt(l2)};
}

} // namespace eval