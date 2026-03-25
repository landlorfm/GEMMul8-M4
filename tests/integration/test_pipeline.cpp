// #include <iostream>
// #include <vector>
// #include <cmath>

// #include "../../include/cpu/cpu_gemm_os2_final.hpp"
// #include "../utils/make_matrix.hpp"

// using namespace oz2;

// // ------------------------------------------------------------
// // compare matrices
// // ------------------------------------------------------------
// static double max_diff(
//     const std::vector<double>& A,
//     const std::vector<double>& B)
// {
//     double m=0.0;

//     for(size_t i=0;i<A.size();i++)
//         m=std::max(m,std::abs(A[i]-B[i]));

//     return m;
// }

// // ------------------------------------------------------------
// // repeated GEMM test
// // ------------------------------------------------------------
// static void test_repeated_gemm(cpu::GemmBackend backend)
// {
//     std::cout<<"\n[Pipeline] repeated GEMM backend="
//              <<(int)backend<<"\n";

//     const size_t m=128;
//     const size_t n=128;
//     const size_t k=128;

//     const unsigned num_moduli=12;

//     std::vector<double> A(m*k);
//     std::vector<double> B(k*n);

//     std::vector<double> C1(m*n);
//     std::vector<double> C2(m*n);

//     makemat::randmat(m,k,A.data(),0.5,111);
//     makemat::randmat(k,n,B.data(),0.5,222);

//     std::vector<int8_t> cached_B;
//     bool B_cache_valid=false;

//     // first call (build cache)
//     cpu::gemm_os2_fp64_final(
//         m,n,k,
//         A.data(),k,
//         B.data(),n,
//         C1.data(),n,
//         num_moduli,
//         1.0,
//         0.0,
//         true,
//         true,
//         backend,
//         &cached_B,
//         &B_cache_valid
//     );

//     // second call (reuse cache)
//     cpu::gemm_os2_fp64_final(
//         m,n,k,
//         A.data(),k,
//         B.data(),n,
//         C2.data(),n,
//         num_moduli,
//         1.0,
//         0.0,
//         true,
//         true,
//         backend,
//         &cached_B,
//         &B_cache_valid
//     );

//     double diff=max_diff(C1,C2);

//     std::cout<<"cache reuse diff="<<diff<<"\n";
// }

// // ------------------------------------------------------------
// // pipeline test
// // ------------------------------------------------------------
// int main()
// {
//     std::cout<<"=== test_pipeline ===\n";

//     test_repeated_gemm(cpu::GemmBackend::SCALAR);

// #ifdef __ARM_NEON
//     test_repeated_gemm(cpu::GemmBackend::NEON);
// #endif

// #ifdef __ARM_FEATURE_SME
//     test_repeated_gemm(cpu::GemmBackend::SME);
// #endif

//     return 0;
// }


#include <iostream>
#include <vector>
#include <cmath>

#include "../../include/cpu/cpu_gemm_os2_final.hpp"
#include "../utils/make_matrix.hpp"

using namespace oz2;

// ------------------------------------------------------------
// compare matrices
// ------------------------------------------------------------
static double max_diff(
    const std::vector<double>& A,
    const std::vector<double>& B)
{
    double m = 0.0;

    for(size_t i=0;i<A.size();i++)
        m = std::max(m,std::abs(A[i]-B[i]));

    return m;
}

// ------------------------------------------------------------
// Case 1 : repeated GEMM (same A,B)
// verifies cache reuse correctness
// ------------------------------------------------------------
static void test_repeated_gemm(cpu::GemmBackend backend)
{
    std::cout<<"\n[Pipeline] repeated GEMM backend="
             <<(int)backend<<"\n";

    const size_t m=128;
    const size_t n=128;
    const size_t k=128;

    const unsigned num_moduli=12;

    std::vector<double> A(m*k);
    std::vector<double> B(k*n);

    std::vector<double> C1(m*n);
    std::vector<double> C2(m*n);

    makemat::randmat(m,k,A.data(),0.5,111);
    makemat::randmat(k,n,B.data(),0.5,222);

    std::vector<int8_t> cached_B;
    bool B_cache_valid=false;

    // first GEMM (build cache)
    cpu::gemm_os2_fp64_final(
        m,n,k,
        A.data(),k,
        B.data(),n,
        C1.data(),n,
        num_moduli,
        1.0,
        0.0,
        true,
        true,
        backend,
        &cached_B,
        &B_cache_valid
    );

    // second GEMM (reuse cache)
    cpu::gemm_os2_fp64_final(
        m,n,k,
        A.data(),k,
        B.data(),n,
        C2.data(),n,
        num_moduli,
        1.0,
        0.0,
        true,
        true,
        backend,
        &cached_B,
        &B_cache_valid
    );

    double diff=max_diff(C1,C2);

    std::cout<<"cache reuse diff="<<diff<<"\n";
}

// ------------------------------------------------------------
// Case 2 : multiple A matrices (B fixed)
// verifies cache stability
// ------------------------------------------------------------
static void test_multi_A(cpu::GemmBackend backend)
{
    std::cout<<"\n[Pipeline] multi-A GEMM backend="
             <<(int)backend<<"\n";

    const size_t m=128;
    const size_t n=128;
    const size_t k=128;

    const unsigned num_moduli=12;

    std::vector<double> A(m*k);
    std::vector<double> B(k*n);

    std::vector<double> C_ref(m*n);
    std::vector<double> C_test(m*n);

    makemat::randmat(k,n,B.data(),0.5,999);

    std::vector<int8_t> cached_B;
    bool B_cache_valid=false;

    for(int i=0;i<3;i++)
    {
        makemat::randmat(m,k,A.data(),0.5,100+i);

        // reference
        for(size_t r=0;r<m;r++)
        for(size_t c=0;c<n;c++)
        {
            long double acc=0;

            for(size_t t=0;t<k;t++)
                acc += (long double)A[r*k+t] *
                       (long double)B[t*n+c];

            C_ref[r*n+c]=(double)acc;
        }

        cpu::gemm_os2_fp64_final(
            m,n,k,
            A.data(),k,
            B.data(),n,
            C_test.data(),n,
            num_moduli,
            1.0,
            0.0,
            true,
            true,
            backend,
            &cached_B,
            &B_cache_valid
        );

        double diff=max_diff(C_ref,C_test);

        std::cout<<"case "<<i<<" diff="<<diff<<"\n";
    }
}


// ------------------------------------------------------------
// Case 3 : backend pipeline
// ------------------------------------------------------------
static void test_backend_pipeline(cpu::GemmBackend backend)
{
    test_repeated_gemm(backend);
    test_multi_A(backend);
}

// ------------------------------------------------------------
// main
// ------------------------------------------------------------
int main()
{
    std::cout<<"=== test_pipeline ===\n";

    test_backend_pipeline(cpu::GemmBackend::SCALAR);

#ifdef __ARM_NEON
    test_backend_pipeline(cpu::GemmBackend::NEON);
#endif

#ifdef __ARM_FEATURE_SME
    test_backend_pipeline(cpu::GemmBackend::SME);
#endif

    return 0;
}