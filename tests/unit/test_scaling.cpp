#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>

#include "../../include/cpu/cpu_scaling_fast.hpp"
#include "../../include/cpu/cpu_scaling_fast_parallel.hpp"
#include "../../include/cpu/cpu_scaling_accu_parallel.hpp"

#include "../utils/make_matrix.hpp"

using namespace oz2;

static void test_fast_vs_parallel()
{
    size_t m = 64;
    size_t n = 64;
    size_t k = 64;

    unsigned num_moduli = 4;

    std::vector<double> A(m*k);
    std::vector<double> B(k*n);

    makemat::randmat(m, k, A.data(), 0.5, 123456);
    makemat::randmat(k, n, B.data(), 0.5, 123456);

    size_t sizeA = m*k*num_moduli;
    size_t sizeB = n*k*num_moduli;

    std::vector<int8_t> A_fast(sizeA);
    std::vector<int8_t> B_fast(sizeB);

    std::vector<int8_t> A_par(sizeA);
    std::vector<int8_t> B_par(sizeB);

    std::vector<int16_t> sftA_fast(m);
    std::vector<int16_t> sftB_fast(n);

    std::vector<int16_t> sftA_par(m);
    std::vector<int16_t> sftB_par(n);

    cpu::fast::scaling_fast_fp64(
        CublasOperation::N,
        CublasOperation::N,
        m,n,k,
        num_moduli,
        A.data(),k,
        A_fast.data(),k,k*m,sftA_fast.data(),
        B.data(),n,
        B_fast.data(),k,k*n,sftB_fast.data(),
        0,false,false
    );

    cpu::fast::scaling_fast_fp64_parallel(
        CublasOperation::N,
        CublasOperation::N,
        m,n,k,
        num_moduli,
        A.data(),k,
        A_par.data(),k,k*m,sftA_par.data(),
        B.data(),n,
        B_par.data(),k,k*n,sftB_par.data(),
        0,false,false
    );

    for(size_t i=0;i<sizeA;i++)
        assert(A_fast[i]==A_par[i]);

    for(size_t i=0;i<sizeB;i++)
        assert(B_fast[i]==B_par[i]);

    std::cout<<"[OK] scaling_fast vs parallel\n";
}

int main()
{
    test_fast_vs_parallel();
    std::cout<<"test_scaling passed\n";
}