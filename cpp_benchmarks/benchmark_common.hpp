#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#define CHECK_HIP(cmd)                                                                                        \
    do                                                                                                        \
    {                                                                                                         \
        hipError_t error__ = (cmd);                                                                           \
        if (error__ != hipSuccess)                                                                            \
        {                                                                                                     \
            std::cerr << "HIP error: " << hipGetErrorString(error__) << " at " << __FILE__ << ':' << __LINE__ \
                      << std::endl;                                                                           \
            std::exit(EXIT_FAILURE);                                                                          \
        }                                                                                                     \
    } while (false)

inline void fill_random_half(half* ptr, size_t size)
{
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<half> host_data(size);
    for (size_t i = 0; i < size; ++i)
    {
        host_data[i] = __float2half(dist(gen));
    }
    CHECK_HIP(hipMemcpy(ptr, host_data.data(), size * sizeof(half), hipMemcpyHostToDevice));
}

inline void fill_random_float(float* ptr, size_t size)
{
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> host_data(size);
    for (size_t i = 0; i < size; ++i)
    {
        host_data[i] = dist(gen);
    }
    CHECK_HIP(hipMemcpy(ptr, host_data.data(), size * sizeof(float), hipMemcpyHostToDevice));
}

inline void fill_random_fp8e5m2(uint8_t* ptr, size_t size)
{
    static constexpr uint8_t finite_e5m2_values[] = {
        0xbc, // -1.0
        0xba, // -0.75
        0xb8, // -0.5
        0xb4, // -0.25
        0x00, //  0.0
        0x34, //  0.25
        0x38, //  0.5
        0x3a, //  0.75
        0x3c, //  1.0
    };
    std::mt19937 gen(42);
    constexpr int finite_count = static_cast<int>(sizeof(finite_e5m2_values) / sizeof(finite_e5m2_values[0]));
    std::uniform_int_distribution<int> dist(0, finite_count - 1);
    std::vector<uint8_t> host_data(size);
    for (size_t i = 0; i < size; ++i)
    {
        host_data[i] = finite_e5m2_values[dist(gen)];
    }
    CHECK_HIP(hipMemcpy(ptr, host_data.data(), size * sizeof(uint8_t), hipMemcpyHostToDevice));
}

struct TimingStats
{
    float avg_ms;
    float std_ms;
    float min_ms;
    float max_ms;
    double avg_tflops;
    double avg_gbps;
};

inline TimingStats summarize_timings(const std::vector<float>& timings_ms, double flops, double bytes)
{
    const float total_ms = std::accumulate(timings_ms.begin(), timings_ms.end(), 0.0f);
    const float avg_ms = total_ms / static_cast<float>(timings_ms.size());
    const double sq_diff_sum = std::accumulate(
        timings_ms.begin(), timings_ms.end(), 0.0,
        [avg_ms](double acc, float elapsed_ms) {
            const double diff = static_cast<double>(elapsed_ms) - static_cast<double>(avg_ms);
            return acc + diff * diff;
        });
    const double std_ms = std::sqrt(sq_diff_sum / static_cast<double>(timings_ms.size()));
    return TimingStats{
        avg_ms,
        static_cast<float>(std_ms),
        *std::min_element(timings_ms.begin(), timings_ms.end()),
        *std::max_element(timings_ms.begin(), timings_ms.end()),
        flops / static_cast<double>(avg_ms) / 1.0e9,
        bytes / static_cast<double>(avg_ms) / 1.0e6,
    };
}

inline void print_timing_stats(const TimingStats& stats)
{
    std::cout << "  avg ms: " << stats.avg_ms << "\n";
    std::cout << "  std ms: " << stats.std_ms << "\n";
    std::cout << "  min ms: " << stats.min_ms << "\n";
    std::cout << "  max ms: " << stats.max_ms << "\n";
    std::cout << "  avg TFLOP/s: " << stats.avg_tflops << "\n";
    std::cout << "  avg GB/s: " << stats.avg_gbps << std::endl;
}
