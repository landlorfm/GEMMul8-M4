#pragma once

#include <chrono>

// ------------------------------------------------------------
// Simple high-resolution timer for benchmarks
//
// Usage:
//
//   Timer t;
//   t.start();
//   kernel();
//   double sec = t.stop();
//
// Return unit: seconds
// ------------------------------------------------------------

class Timer
{
public:

    using clock = std::chrono::high_resolution_clock;

    Timer() = default;

    // start timer
    inline void start()
    {
        start_time_ = clock::now();
        running_ = true;
    }

    // stop timer and return elapsed time (seconds)
    inline double stop()
    {
        if (!running_)
            return 0.0;

        auto end = clock::now();
        running_ = false;

        std::chrono::duration<double> elapsed = end - start_time_;
        return elapsed.count();
    }

private:

    clock::time_point start_time_;
    bool running_ = false;
};