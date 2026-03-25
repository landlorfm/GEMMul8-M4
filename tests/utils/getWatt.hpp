// #pragma once
// #include <chrono>
// #include <cstdint>
// #include <functional>
// #include <vector>
// #include <cstdio>

// #include <unistd.h>
// #include <sys/resource.h>
// #include <libproc.h>
// #include <mach/mach.h>
// #include <mach/task_info.h>

// namespace getWatt {

// struct PowerResult {
//     double watts;
//     double time_sec;
//     double gflops;
// };

// // Apple Silicon 各核心的近似功耗密度（W/GHz·core），由实测 TDP 反推
// // P 核约 2.5W@3.7GHz, E 核约 0.3W@2.0GHz
// // 这里用保守的 CPU active ratio × 峰值 TDP 估算
// static constexpr double kM4_TDP_W = 38.0;   // M4 Pro 的 CPU TDP（W），可按实际芯片修改

// // 读取当前进程累计 CPU 时间（user+sys, 单位 nanoseconds）
// static uint64_t cpu_time_ns()
// {
//     task_power_info_v2_data_t info{};
//     mach_msg_type_number_t count = TASK_POWER_INFO_V2_COUNT;
//     if (task_info(mach_task_self(), TASK_POWER_INFO_V2,
//                   reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
//     {
//         // total_user / total_system 单位是 ns（macOS 10.9+）
//         return info.cpu_energy.total_user + info.cpu_energy.total_system;
//     }

//     // fallback：getrusage（精度略低，单位 us）
//     struct rusage ru{};
//     getrusage(RUSAGE_SELF, &ru);
//     return (static_cast<uint64_t>(ru.ru_utime.tv_sec)  +
//             static_cast<uint64_t>(ru.ru_stime.tv_sec)) * 1'000'000'000ULL
//          + (static_cast<uint64_t>(ru.ru_utime.tv_usec) +
//             static_cast<uint64_t>(ru.ru_stime.tv_usec)) * 1'000ULL;
// }

// // Returns {avg_watts, wall_time_sec}
// // avg_watts 是通过 CPU utilization × TDP 的估算值，无需 sudo
// std::vector<double> getWatt(const std::function<void()>& func,
//                             size_t /*m*/, size_t /*n*/, size_t /*k*/)
// {
//     // ── 先尝试 ri_billed_energy（部分系统有效）────────────────────
//     {
//         const pid_t pid = getpid();
//         rusage_info_v4 ri_before{}, ri_after{};

//         if (proc_pid_rusage(pid, RUSAGE_INFO_V4,
//                             reinterpret_cast<rusage_info_t*>(&ri_before)) == 0
//             && ri_before.ri_billed_energy > 0)          // 字段有效才走这条路
//         {
//             auto t0 = std::chrono::high_resolution_clock::now();
//             func();
//             double wall = std::chrono::duration<double>(
//                 std::chrono::high_resolution_clock::now() - t0).count();

//             proc_pid_rusage(pid, RUSAGE_INFO_V4,
//                             reinterpret_cast<rusage_info_t*>(&ri_after));

//             uint64_t delta = ri_after.ri_billed_energy - ri_before.ri_billed_energy;
//             if (delta > 0)
//                 return {static_cast<double>(delta) * 1e-9 / wall, wall};
//         }
//     }

//     // ── fallback：CPU utilization × TDP 估算 ─────────────────────
//     uint64_t cpu_before = cpu_time_ns();
//     auto     t0         = std::chrono::high_resolution_clock::now();

//     func();

//     double   wall_sec   = std::chrono::duration<double>(
//         std::chrono::high_resolution_clock::now() - t0).count();
//     uint64_t cpu_after  = cpu_time_ns();

//     // CPU utilization = 进程实际用掉的 CPU 时间 / 墙钟时间
//     // （多核时可能 > 1，表示使用了多个核心）
//     double cpu_time_used = static_cast<double>(cpu_after - cpu_before) * 1e-9;
//     double utilization   = cpu_time_used / wall_sec;   // 核心数等效利用率

//     // 估算功耗：利用率 × TDP
//     // 单核峰值约 TDP/总核数；全部 P 核跑满时接近整个 TDP
//     double estimated_w = std::min(utilization / 10.0, 1.0) * kM4_TDP_W;
//     //                              ^^^^^ 10 = M4 Pro P核数，按实际芯片修改

//     return {estimated_w, wall_sec};

// template<typename Func>
// PowerResult measure(
//     Func&& func,
//     size_t m, size_t n, size_t k)
// {
//     auto res = getWatt(func, m, n, k);

//     double ops = 2.0 * m * n * k;
//     double gflops = ops / res[1] / 1e9;

//     return {res[0], res[1], gflops};
// }

// } // namespace getWatt



#pragma once
#include <chrono>
#include <cstdint>
#include <functional>
#include <vector>
#include <cstdio>

#include <unistd.h>
#include <sys/resource.h>
#include <libproc.h>
#include <mach/mach.h>
#include <mach/task_info.h>

namespace getWatt {

struct PowerResult {
    double watts;
    double time_sec;
    double gflops;
};

// M4 Pro CPU TDP（W），可按实际芯片修改
// M4 Pro: 12 P-core + E-core 组合，整包 TDP ~38W
static constexpr double kM4_TDP_W     = 38.0;
// M4 Pro 物理核心总数（P核 + E核），用于把 cpu_time → 利用率
// 这里保守取物理核心数上限；实际上 getconf NPROCESSORS_ONLN 更准
static constexpr int    kM4_NCORES    = 14;   // 10P + 4E = 14

// 读取当前进程累计 CPU 时间（user+sys，单位 nanoseconds）
static uint64_t cpu_time_ns()
{
    task_power_info_v2_data_t info{};
    mach_msg_type_number_t count = TASK_POWER_INFO_V2_COUNT;
    if (task_info(mach_task_self(), TASK_POWER_INFO_V2,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
    {
        // total_user / total_system 单位是 ns（macOS 10.9+）
        return info.cpu_energy.total_user + info.cpu_energy.total_system;
    }

    // fallback：getrusage（精度略低，单位 us）
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (static_cast<uint64_t>(ru.ru_utime.tv_sec)  +
            static_cast<uint64_t>(ru.ru_stime.tv_sec)) * 1'000'000'000ULL
         + (static_cast<uint64_t>(ru.ru_utime.tv_usec) +
            static_cast<uint64_t>(ru.ru_stime.tv_usec)) * 1'000ULL;
}

// Returns {avg_watts, wall_time_sec}
// 优先使用 ri_billed_energy（单位 nW·h，需转换），无 sudo 可用
// fallback：CPU utilization × TDP 估算
std::vector<double> getWatt(const std::function<void()>& func,
                            size_t /*m*/, size_t /*n*/, size_t /*k*/)
{
    // ── 尝试 ri_billed_energy ────────────────────────────────────────
    // macOS 单位：纳瓦时（nW·h）
    // 转换：nW·h × 3600 × 1e-9 = 焦耳
    {
        const pid_t pid = getpid();
        rusage_info_v4 ri_before{}, ri_after{};

        if (proc_pid_rusage(pid, RUSAGE_INFO_V4,
                            reinterpret_cast<rusage_info_t*>(&ri_before)) == 0
            && ri_before.ri_billed_energy > 0)   // 字段有效才走此路
        {
            auto t0 = std::chrono::high_resolution_clock::now();
            func();
            double wall = std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t0).count();

            proc_pid_rusage(pid, RUSAGE_INFO_V4,
                            reinterpret_cast<rusage_info_t*>(&ri_after));

            uint64_t delta_nwh = ri_after.ri_billed_energy
                               - ri_before.ri_billed_energy;
            if (delta_nwh > 0 && wall > 0.0) {
                // nW·h → J：× 3600 × 1e-9
                double joules = static_cast<double>(delta_nwh)  * 1e-9;
                double avg_w  = joules / wall;
                return {avg_w, wall};
            }
        }
    }

    // ── fallback：CPU utilization × TDP 估算 ─────────────────────────
    // cpu_time_used 是所有线程消耗的 CPU 时间之和（纳秒 → 秒）
    // utilization = cpu_time_used / wall_sec / kM4_NCORES
    //             = 等效单核利用率（0..1）
    // 估算功耗 = utilization × TDP
    uint64_t cpu_before = cpu_time_ns();
    auto     t0         = std::chrono::high_resolution_clock::now();

    func();

    double   wall_sec  = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - t0).count();
    uint64_t cpu_after = cpu_time_ns();

    double cpu_time_used = static_cast<double>(cpu_after - cpu_before) * 1e-9;

    // 把多核 CPU 时间折算成 [0,1] 的利用率，再乘 TDP
    // 除以核心数 + clamp 到 [0,1] 防止超出物理上限
    double utilization   = cpu_time_used / (wall_sec * kM4_NCORES);
    utilization          = std::min(std::max(utilization, 0.0), 1.0);
    double estimated_w   = utilization * kM4_TDP_W;

    return {estimated_w, wall_sec};
}   

template<typename Func>
PowerResult measure(
    Func&& func,
    size_t m, size_t n, size_t k)
{
    auto res = getWatt(func, m, n, k);

    double ops    = 2.0 * m * n * k;
    double gflops = ops / res[1] / 1e9;

    return {res[0], res[1], gflops};
}

} // namespace getWatt