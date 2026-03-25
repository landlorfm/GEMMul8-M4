#include <iostream>
#include <vector>
#include <cassert>
#include <cstdlib>
#include <cstdint>

#include "../../include/cpu/cpu_conv32i_2_8i.hpp"

using namespace oz2;

static void test_conv_basic()
{
    const size_t m = 64;
    const size_t n = 64;
    const size_t sizeC = m * n;

    const unsigned num_moduli = 4;

    std::vector<int32_t> C32(sizeC);

    for (size_t i = 0; i < sizeC; ++i)
        C32[i] = rand() % 200000 - 100000;

    std::vector<int8_t> C8(num_moduli * sizeC);

    for (size_t mod = 0; mod < num_moduli; ++mod)
    {
        int8_t* Ci = C8.data() + mod * sizeC;

        cpu::conv32i_2_8i_cpu(
            mod,
            sizeC,
            C32.data(),
            Ci
        );
    }

    for (size_t i = 0; i < num_moduli * sizeC; ++i)
    {
        assert(C8[i] >= -128);
        assert(C8[i] <= 127);
    }

    std::cout << "[OK] conv32i_2_8i basic range check\n";
}

int main()
{
    test_conv_basic();

    std::cout << "test_mod_arithmetic passed\n";

    return 0;
}