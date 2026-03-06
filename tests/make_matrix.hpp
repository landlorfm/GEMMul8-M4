#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>
#include <random>
#include <algorithm>
#include <thread>
#include <mutex>
#include <memory>


namespace makemat {
namespace cpu{
// ============================================================================
// 随机数状态类（替代CUDA的curandState）
// ============================================================================
class CPUCurandState {
    private:
        std::mt19937_64 generator;
        std::uniform_real_distribution<double> uniform_dist;
        std::normal_distribution<double> normal_dist;
        
    public:
        CPUCurandState(unsigned long long seed, unsigned long long sequence = 0, unsigned long long offset = 0) {
            // 将种子、序列号和偏移量组合以创建唯一的种子
            std::seed_seq seed_seq{
                static_cast<uint32_t>(seed >> 32),
                static_cast<uint32_t>(seed & 0xFFFFFFFF),
                static_cast<uint32_t>(sequence),
                static_cast<uint32_t>(offset)
            };
            
            generator.seed(seed_seq);
            uniform_dist = std::uniform_real_distribution<double>(0.0, 1.0);
            normal_dist = std::normal_distribution<double>(0.0, 1.0);
        }
        
        double uniform_double() {
            return uniform_dist(generator);
        }
        
        double normal_double() {
            return normal_dist(generator);
        }
    };
    
    // ============================================================================
    // 单精度版本 - CPU实现
    // ============================================================================
    static inline void randmat_kernel_cpu_float(
        size_t m,                      // rows of A
        size_t n,                      // columns of A
        float* A,                      // output
        float phi,                     // difficulty for matrix multiplication
        unsigned long long seed,       // seed for random numbers
        size_t start_idx,              // 起始索引
        size_t end_idx                 // 结束索引（不包含）
    ) {
        for (size_t idx = start_idx; idx < end_idx; ++idx) {
            CPUCurandState state(seed, idx, 0);
            const float rand = static_cast<float>(state.uniform_double());
            const float randn = static_cast<float>(state.normal_double());
            A[idx] = (rand - 0.5f) * std::exp(randn * phi);
        }
    }
    
    void randmat_cpu(
        size_t m,                      // rows of A
        size_t n,                      // columns of A
        float* A,                      // output
        float phi,                     // difficulty for matrix multiplication
        unsigned long long seed        // seed for random numbers
    ) {
        const size_t total_elements = m * n;
        
        // 确定使用的线程数（根据硬件并发性）
        const unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency());
        
        // 计算每个线程处理的元素数量
        const size_t elements_per_thread = (total_elements + num_threads - 1) / num_threads;
        
        // 创建线程容器
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        
        // 启动线程
        for (unsigned int t = 0; t < num_threads; ++t) {
            const size_t start_idx = t * elements_per_thread;
            const size_t end_idx = std::min(start_idx + elements_per_thread, total_elements);
            
            if (start_idx < end_idx) {
                threads.emplace_back(
                    randmat_kernel_cpu_float,
                    m, n, A, phi, seed, start_idx, end_idx
                );
            }
        }
        
        // 等待所有线程完成
        for (auto& thread : threads) {
            thread.join();
        }
    }
    
    // ============================================================================
    // 双精度版本 - CPU实现
    // ============================================================================
    static inline void randmat_kernel_cpu_double(
        size_t m,                      // rows of A
        size_t n,                      // columns of A
        double* A,                     // output
        double phi,                    // difficulty for matrix multiplication
        unsigned long long seed,       // seed for random numbers
        size_t start_idx,              // 起始索引
        size_t end_idx                 // 结束索引（不包含）
    ) {
        for (size_t idx = start_idx; idx < end_idx; ++idx) {
            CPUCurandState state(seed, idx, 0);
            const double rand = state.uniform_double();
            const double randn = state.normal_double();
            A[idx] = (rand - 0.5) * std::exp(randn * phi);
        }
    }
    
    void randmat_cpu(
        size_t m,                      // rows of A
        size_t n,                      // columns of A
        double* A,                     // output
        double phi,                    // difficulty for matrix multiplication
        unsigned long long seed        // seed for random numbers
    ) {
        const size_t total_elements = m * n;
        
        // 确定使用的线程数（根据硬件并发性）
        const unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency());
        
        // 计算每个线程处理的元素数量
        const size_t elements_per_thread = (total_elements + num_threads - 1) / num_threads;
        
        // 创建线程容器
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        
        // 启动线程
        for (unsigned int t = 0; t < num_threads; ++t) {
            const size_t start_idx = t * elements_per_thread;
            const size_t end_idx = std::min(start_idx + elements_per_thread, total_elements);
            
            if (start_idx < end_idx) {
                threads.emplace_back(
                    randmat_kernel_cpu_double,
                    m, n, A, phi, seed, start_idx, end_idx
                );
            }
        }
        
        // 等待所有线程完成
        for (auto& thread : threads) {
            thread.join();
        }
    }
    
    // ============================================================================
    // 模板版本（可选，更通用）
    // ============================================================================
    template <typename T>
    void randmat_cpu_template(
        size_t m,
        size_t n,
        T* A,
        T phi,
        unsigned long long seed
    ) {
        const size_t total_elements = m * n;
        const unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency());
        const size_t elements_per_thread = (total_elements + num_threads - 1) / num_threads;
        
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        
        for (unsigned int t = 0; t < num_threads; ++t) {
            const size_t start_idx = t * elements_per_thread;
            const size_t end_idx = std::min(start_idx + elements_per_thread, total_elements);
            
            if (start_idx < end_idx) {
                threads.emplace_back([=]() {
                    for (size_t idx = start_idx; idx < end_idx; ++idx) {
                        CPUCurandState state(seed, idx, 0);
                        const T rand = static_cast<T>(state.uniform_double());
                        const T randn = static_cast<T>(state.normal_double());
                        A[idx] = (rand - static_cast<T>(0.5)) * std::exp(randn * phi);
                    }
                });
            }
        }
        
        for (auto& thread : threads) {
            thread.join();
        }
    }
    
    // ============================================================================
    // 单线程版本（简单但可能较慢）
    // ============================================================================
    void randmat_cpu_single_thread(
        size_t m,
        size_t n,
        float* A,
        float phi,
        unsigned long long seed
    ) {
        const size_t total_elements = m * n;
        for (size_t idx = 0; idx < total_elements; ++idx) {
            CPUCurandState state(seed, idx, 0);
            const float rand = static_cast<float>(state.uniform_double());
            const float randn = static_cast<float>(state.normal_double());
            A[idx] = (rand - 0.5f) * std::exp(randn * phi);
        }
    }
    
    void randmat_cpu_single_thread(
        size_t m,
        size_t n,
        double* A,
        double phi,
        unsigned long long seed
    ) {
        const size_t total_elements = m * n;
        for (size_t idx = 0; idx < total_elements; ++idx) {
            CPUCurandState state(seed, idx, 0);
            const double rand = state.uniform_double();
            const double randn = state.normal_double();
            A[idx] = (rand - 0.5) * std::exp(randn * phi);
        }
    }



} // makemat
} // cpu
