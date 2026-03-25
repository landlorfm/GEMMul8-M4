#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>

#include "../../include/cpu/cpu_gemm_os2_final.hpp"
#include "../utils/make_matrix.hpp"
#include "../utils/eval.hpp"

using namespace oz2;

// ------------------------------------------------------------
// error computation
// ------------------------------------------------------------
static void compute_error(
    const std::vector<double>& ref,
    const std::vector<double>& test,
    double& max_abs,
    double& max_rel)
{
    max_abs = 0.0;
    max_rel = 0.0;

    for(size_t i=0;i<ref.size();i++)
    {
        double diff = std::abs(ref[i]-test[i]);
        max_abs = std::max(max_abs,diff);

        double denom = std::abs(ref[i]) + 1e-30;
        max_rel = std::max(max_rel,diff/denom);
    }
}


// ------------------------------------------------------------
// run correctness test
// ------------------------------------------------------------
static void run_case(
    size_t m,
    size_t n,
    size_t k,
    unsigned num_moduli,
    cpu::GemmBackend backend)
{
    std::vector<double> A(m*k);
    std::vector<double> B(k*n);

    std::vector<double> C_ref_high(m*n);
    std::vector<double> C_ref_low(m*n);
    std::vector<double> C_test(m*n);

    makemat::randmat(m,k,A.data(),0.5,1234);
    makemat::randmat(k,n,B.data(),0.5,5678);

    eval::simple_gemm(
        m,n,k,
        A.data(),
        B.data(),
        C_ref_high.data(),
        C_ref_low.data());

    std::vector<int8_t> cached_B;
    bool B_cache_valid=false;

    cpu::gemm_os2_fp64_final(
        m,n,k,
        A.data(),k,
        B.data(),n,
        C_test.data(),n,
        num_moduli,
        1.0,
        0.0,
        true,   // fastmode
        true,   // parallel scaling
        backend,
        &cached_B,
        &B_cache_valid
    );

    double max_abs,max_rel;
    compute_error(C_ref_high,C_test,max_abs,max_rel);

    std::cout
        <<"backend="<<(int)backend
        <<" mod="<<num_moduli
        <<" max_abs="<<max_abs
        <<" max_rel="<<max_rel
        <<std::endl;
}




// ------------------------------------------------------------
// backend sweep
// ------------------------------------------------------------
static void test_backend(cpu::GemmBackend backend)
{
    const size_t m=128;
    const size_t n=128;
    const size_t k=128;

    // const size_t m=1024;
    // const size_t n=1024;
    // const size_t k=1024;

    // const size_t m=128;
    // const size_t n=64;
    // const size_t k=128;

    // const size_t m=64;
    // const size_t n=32;
    // const size_t k=64;

    std::cout<<"\nBackend "<<(int)backend<<"\n";

    const unsigned moduli_list[]={2,4,6,8,10,12,14,16};

    for(auto s:moduli_list)
        run_case(m,n,k,s,backend);
}

// ------------------------------------------------------------
// main
// ------------------------------------------------------------
int main()
{
    std::cout<<"=== test_gemm_os2 (accuracy) ===\n";

   // test_backend(cpu::GemmBackend::SCALAR);

#ifdef __ARM_NEON
   test_backend(cpu::GemmBackend::NEON);
#endif

#ifdef __ARM_FEATURE_SME
    test_backend(cpu::GemmBackend::SME);
#endif

    return 0;
}