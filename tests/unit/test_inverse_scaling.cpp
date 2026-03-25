#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>

#include "../../include/cpu/cpu_inverse_scaling.hpp"

using namespace oz2;

static void test_inverse_scaling_basic()
{
    size_t m = 64;
    size_t n = 64;

    unsigned num_moduli = 4;

    size_t size = num_moduli*m*n;

    std::vector<int8_t> C8i(size);

    for(size_t i=0;i<size;i++)
        C8i[i] = rand()%255 - 128;

    std::vector<double> C(m*n,0);

    std::vector<int16_t> sftA(m);
    std::vector<int16_t> sftB(n);

    for(size_t i=0;i<m;i++) sftA[i]=rand()%20-10;
    for(size_t i=0;i<n;i++) sftB[i]=rand()%20-10;

    cpu::inverse_scaling_fp64(
        true,
        num_moduli,
        m,n,
        C8i.data(),
        n,
        m*n,
        C.data(),
        n,
        sftA.data(),
        sftB.data(),
        1.0,
        0.0
    );

    for(double v:C)
        assert(std::isfinite(v));

    std::cout<<"[OK] inverse_scaling\n";
}

int main()
{
    test_inverse_scaling_basic();
    std::cout<<"test_inverse_scaling passed\n";
}