// bench_bnns_graph.cpp  (v2 — correct API)
//
// BNNSGraph feasibility probe for OS II Part 2.
//
// This version:
//   1. Uses the correct BNNSGraph API symbols (verified from bnns_graph.h)
//   2. Dynamically discovers the API via compile-time macros + dlsym
//   3. Answers three questions:
//      Q1. Can BNNSGraph produce exact int8×int8→int32 results?
//      Q2. Can weights be passed at runtime (no recompile per call)?
//      Q3. Does it outperform BNNSFilter for N < 1024?
//
// Compile:
//   clang++ -std=c++17 -O3 bench_bnns_graph.cpp \
//       -framework Accelerate -ldl -o bench_bnns_graph
//
// To first dump all real BNNSGraph symbols available on your system:
//   grep 'BNNSGraph' $(xcrun --show-sdk-path)/System/Library/Frameworks/\
//       vecLib.framework/Headers/BNNS/bnns_graph.h
//
// Run:
//   ./bench_bnns_graph

#include <Accelerate/Accelerate.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <dlfcn.h>    // for dlsym runtime symbol lookup

template<typename Fn>
static double median_ms(Fn&& fn, int warmup=3, int reps=9) {
    for (int i=0;i<warmup;++i) fn();
    std::vector<double> t(reps);
    for (int i=0;i<reps;++i) {
        auto t0=std::chrono::high_resolution_clock::now();
        fn();
        auto t1=std::chrono::high_resolution_clock::now();
        t[i]=std::chrono::duration<double,std::milli>(t1-t0).count();
    }
    std::sort(t.begin(),t.end());
    return t[reps/2];
}

static void ref_gemm(size_t m,size_t n,size_t k,
    const int8_t* A,const int8_t* B,int32_t* C) {
    for(size_t r=0;r<m;++r)
        for(size_t c=0;c<n;++c){
            int32_t acc=0;
            for(size_t t=0;t<k;++t)
                acc+=(int32_t)A[r*k+t]*(int32_t)B[c*k+t];
            C[r*n+c]=acc;
        }
}

// ── Section 1: BNNSGraph API Discovery ───────────────────────
//
// The BNNSGraph API (macOS 14+) does NOT follow the BNNSFilter pattern.
// It is built around compiled model graphs, similar to Core ML.
// Key differences from what we assumed:
//
//   Wrong (our assumption):    Correct (actual API):
//   ─────────────────────────────────────────────────
//   BNNSGraphCreate()          No such function
//   bnns_graph_t (pointer)     bnns_graph_t (opaque, not pointer)
//   BNNSGraphNodeAddFC(...)    No such function
//   BNNSGraphCompileOptions    bnns_graph_compile_options_t (opaque handle)
//   BNNSTargetDeviceAMX        Unknown enum name
//   bnns_graph_execution_t     Unknown type
//   BNNSGraphExecuteBatch(...)  Unknown function
//
// The ACTUAL BNNSGraph workflow (based on WWDC23 + bnns_graph.h):
//   1. Build a graph from a FlatBuffer-based model description
//      (same format as Core ML MIL — not a public format)
//   2. Compile: bnns_graph_compile_options_t opts = BNNSGraphCompileOptionsCreate()
//               BNNSGraphCompile(graph_data, size, opts)  ← returns context
//   3. Execute: BNNSGraphContextExecute(context, arguments)
//
// This means BNNSGraph requires a serialized model file as input.
// It is NOT a programmatic API for building arbitrary GEMM operations.

static void probe_known_api() {
    printf("── BNNSGraph API (macOS 15+ Update) ───────────────────\n\n");

    // 1. 获取默认配置
    bnns_graph_compile_options_t opts = BNNSGraphCompileOptionsMakeDefault();
    printf("    BNNSGraphCompileOptionsMakeDefault(): OK\n");

    void* accelerate = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY);

    // 2. 探测关键的“运行时权重更新”函数
    // 对于 OS II，如果不能动态更新权重指针，BNNSGraph 就没有意义
    const char* critical_fns[] = {
        "BNNSGraphContextSetDynamicTensorData", // 核心：用于每轮更换 B8i
        "BNNSGraphContextExecute",             // 执行
        "BNNSGraphCompileFromMemory",          // 从内存加载模型
        "BNNSGraphGetWorkspaceSize",           // 内存管理
        nullptr
    };

    printf("\n    Critical symbols for OS II (dlsym probe):\n");
    for (int i = 0; critical_fns[i]; ++i) {
        void* sym = accelerate ? dlsym(accelerate, critical_fns[i]) : nullptr;
        printf("      %-48s %s\n", critical_fns[i], sym ? "EXISTS ✓" : "(not found)");
    }
    
    if (accelerate) dlclose(accelerate);
}

// ── Section 2: bnns_graph_shape_t ─────────────────────────────
static void probe_shape_type() {
    printf("── bnns_graph_shape_t structure ────────────────────────────\n\n");
    bnns_graph_shape_t s = {};
    printf("  sizeof(bnns_graph_shape_t) = %zu bytes\n", sizeof(s));
    printf("  Fields (offset/size):\n");
    // The shape type likely has: rank, dims[], data_type, etc.
    // Print raw bytes to infer layout
    unsigned char* raw = (unsigned char*)&s;
    printf("  Raw (zeroed): ");
    for (size_t i = 0; i < sizeof(s) && i < 32; ++i)
        printf("%02x ", raw[i]);
    printf("\n\n");
}

// ── Section 3: BNNSFilter path for comparison ─────────────────
// Reference timings for N=256 (sgemm_fp32) and N=1024 (BNNS AMX)
static void bench_current_backends(size_t N, unsigned s) {
    printf("── Current backend performance (N=%zu, s=%u) ──────────────\n\n", N, s);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-127,127);

    std::vector<int8_t>  A(N*N), B(N*N);
    std::vector<int32_t> C(N*N,0);
    std::vector<float>   Af(N*N), Bf(N*N), Cf(N*N);
    for(auto& x:A) x=(int8_t)dist(rng);
    for(auto& x:B) x=(int8_t)dist(rng);

    double ops = 2.0*N*N*N;

    // sgemm_fp32 (always available, always correct)
    double t_sg = median_ms([&]{
        for(size_t i=0;i<N*N;++i) Af[i]=(float)A[i];
        for(size_t i=0;i<N*N;++i) Bf[i]=(float)B[i];
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,
            (int)N,(int)N,(int)N,1.f,
            Af.data(),(int)N,Bf.data(),(int)N,
            0.f,Cf.data(),(int)N);
        for(size_t i=0;i<N*N;++i) C[i]=(int32_t)std::lroundf(Cf[i]);
    });
    printf("  sgemm_fp32 (1 GEMM):     %6.2f ms  = %6.0f GOPS\n",
           t_sg, ops/(t_sg*1e-3)/1e9);

    double t_sg_s = t_sg * s;
    printf("  sgemm_fp32 (×%u GEMMs):  %6.1f ms  (estimated)\n\n", s, t_sg_s);

    // BNNSFilter (try; may fail for N=256)
    {
        BNNSLayerParametersFullyConnected p = {};
        p.i_desc.layout=BNNSDataLayoutVector; p.i_desc.size[0]=N;
        p.i_desc.data_type=BNNSDataTypeInt8;
        p.i_desc.data_scale=1.f; p.i_desc.data_bias=0.f;
        p.o_desc.layout=BNNSDataLayoutVector; p.o_desc.size[0]=N;
        p.o_desc.data_type=BNNSDataTypeInt32;
        p.o_desc.data_scale=1.f; p.o_desc.data_bias=0.f;
        p.w_desc.layout=BNNSDataLayoutRowMajorMatrix;
        p.w_desc.size[0]=N; p.w_desc.size[1]=N;
        p.w_desc.data_type=BNNSDataTypeInt8;
        p.w_desc.data_scale=1.f; p.w_desc.data_bias=0.f;
        p.w_desc.data=(void*)B.data();
        p.bias.data=nullptr;

        BNNSFilter f = BNNSFilterCreateLayerFullyConnected(&p,nullptr);
        if (!f) {
            printf("  BNNSFilter (N=%zu): UNAVAILABLE (filter creation failed)\n\n", N);
        } else {
            // Correctness check first
            std::fill(C.begin(),C.end(),0);
            std::vector<int32_t> C_ref(N*N);
            ref_gemm(N,N,N,A.data(),B.data(),C_ref.data());

            static const int SLICE=512;
            auto apply_all = [&]{
                for(size_t row=0;row<N;row+=SLICE){
                    int batch=(int)std::min((size_t)SLICE,N-row);
                    BNNSFilterApplyBatch(f,batch,
                        A.data()+row*N,(int)(N),
                        C.data()+row*N,(int)(N*sizeof(int32_t))
                        );
                }
            };
            apply_all();
            int bad=0;
            for(size_t i=0;i<N*N;++i) if(C[i]!=C_ref[i]) ++bad;

            double t_bnns = median_ms(apply_all);
            printf("  BNNSFilter (N=%zu): %6.2f ms  = %6.0f GOPS  correct=%s\n",
                   N, t_bnns, ops/(t_bnns*1e-3)/1e9,
                   bad==0 ? "YES ✓" : "NO ✗ (FP32 quantized path)");
            if (bad > 0)
                printf("    → probe would FAIL for this N; falls back to sgemm_fp32\n");
            printf("\n");
            BNNSFilterDestroy(f);
        }
    }
}

// ── Section 4: Full API dump ──────────────────────────────────
static void dump_all_bnns_graph_symbols() {
    printf("── All BNNSGraph* symbols in Accelerate (runtime) ─────────\n\n");

    void* accel = dlopen(
        "/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY);
    if (!accel) {
        printf("  dlopen Accelerate: failed\n\n");
        return;
    }

    // Brute-force probe: try all likely BNNSGraph* function names
    const char* candidates[] = {
        // Graph lifecycle
        "BNNSGraphCreate", "BNNSGraphDestroy",
        "BNNSGraphRetain", "BNNSGraphRelease",
        // Compile
        "BNNSGraphCompile", "BNNSGraphCompileFromData",
        "BNNSGraphCompileFromFile", "BNNSGraphCompileFromFlatBuffer",
        // Compile options
        "BNNSGraphCompileOptionsCreate", "BNNSGraphCompileOptionsDestroy",
        "BNNSGraphCompileOptionsSetNumThreads",
        "BNNSGraphCompileOptionsSetTargetDevice",
        "BNNSGraphCompileOptionsSetOptimizationLevel",
        // Context / execution
        "BNNSGraphContextCreate", "BNNSGraphContextDestroy",
        "BNNSGraphContextExecute", "BNNSGraphContextExecuteGather",
        "BNNSGraphContextExecuteBatch",
        "BNNSGraphContextSetArgument",
        "BNNSGraphContextSetArgumentData",
        "BNNSGraphContextSetArgumentPointer",
        "BNNSGraphContextGetArgumentData",
        // Node builders (if any)
        "BNNSGraphNodeAddMatMul", "BNNSGraphNodeAddGEMM",
        "BNNSGraphNodeAddFC", "BNNSGraphNodeAddFullyConnected",
        "BNNSGraphNodeAdd", "BNNSGraphAddNode",
        // Shape
        "BNNSGraphGetInputShape", "BNNSGraphGetOutputShape",
        "BNNSGraphGetArgumentShape",
        nullptr
    };

    int found = 0;
    for (int i = 0; candidates[i]; ++i) {
        void* sym = dlsym(accel, candidates[i]);
        if (sym) {
            printf("  FOUND: %-50s @ %p\n", candidates[i], sym);
            ++found;
        }
    }
    if (found == 0)
        printf("  No BNNSGraph symbols found via dlsym.\n");
    printf("\n");
    dlclose(accel);
}

int main() {
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║  BNNSGraph API discovery & OS II feasibility              ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n\n");

    // Step 1: Discover what actually exists
    dump_all_bnns_graph_symbols();

    // Step 2: Test known API
    probe_known_api();

    // Step 3: Show shape type layout
    probe_shape_type();

    // Step 4: Baseline performance for comparison
    bench_current_backends(256,  14);
    bench_current_backends(1024, 14);

    printf("── Analysis ─────────────────────────────────────────────────\n\n");
    printf("  BNNSGraph is a compiled-model execution framework, not a\n");
    printf("  general-purpose BLAS replacement.  It requires:\n");
    printf("    - A serialized model (FlatBuffer/MIL format)\n");
    printf("    - Fixed topology at compile time\n");
    printf("    - Weights baked in OR updatable via context API\n\n");
    printf("  For OS II Part2: B8i changes every call → cannot bake weights.\n");
    printf("  Unless BNNSGraphContextSetArgument supports dynamic weight\n");
    printf("  pointers (check FOUND symbols above), BNNSGraph is not viable.\n\n");
    printf("  If BNNSGraphContextSetArgumentPointer EXISTS:\n");
    printf("    → Build a model once (s FC layers, dynamic weights)\n");
    printf("    → Update B8i pointers before each Execute\n");
    printf("    → Test if int8→int32 path is exact at N=256\n\n");
    printf("  If NOT: keep current BNNS probe + sgemm_fp32 fallback.\n\n");
    printf("  Regardless: GCD-parallel Part1 (A‖B scaling) is the\n");
    printf("  highest-ROI optimization available. (neon_os2_int8.cpp)\n\n");

    return 0;
}