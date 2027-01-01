#pragma once
#include "xpu/buffer.hpp"
#include "xpu/config.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <ratio>
#include <vector>
#include <xpu/xpu.hpp>

namespace {
inline void clobber_memory() { asm volatile("" : : : "memory"); }

void saxpy_std(const float *x, float *y, float alpha, std::size_t n) {
  for (std::size_t i{}; i < n; ++i)
    y[i] = alpha * x[i] + y[i];
}

struct saxpy_xpu_fcn {
  const float *x;
  float *y;
  float alpha;

  XPU_CUDA_CALLABLE
  void operator()(const xpu::array<std::size_t, 1> &index) const {
    const auto i = index[0];
    y[i] = alpha * x[i] + y[i];
  }
};

void saxpy_xpu(const float *x, float *y, float alpha, std::size_t n) {
  const xpu::range<1> range{{0}, {n}, {1}};
  xpu::parallel_for(range, saxpy_xpu_fcn{x, y, alpha});
}

// Returns the average running time in ms of the Saxpy routine over a fixed
// number of iterations.
template <auto Saxpy>
double measure_ms(const float *x, float *y, float alpha, std::size_t n,
                  std::size_t iters) {
  if constexpr (Saxpy == saxpy_xpu) {
    xpu::fill_n(y, n, 1.0f);
#if defined(XPU_CUDA)
    xpu::cu_check(cudaDeviceSynchronize());
#endif
  } else {
    std::fill_n(y, n, 1.0f);
  }
  clobber_memory();
  const auto start{std::chrono::steady_clock::now()};
  for (std::size_t i{}; i < iters; ++i) {
    Saxpy(x, y, alpha, n);
    clobber_memory();
  }
#if defined(XPU_CUDA)
  if constexpr (Saxpy == saxpy_xpu) {
    xpu::cu_check(cudaDeviceSynchronize());
  }
#endif
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
             .count() /
         iters;
}

} // namespace

inline int run_saxpy_cases() {
  constexpr float kAlpha{13.0f};
  constexpr std::size_t kIters{200};

  for (const std::size_t n : {1uz << 8, 1uz << 20, 1uz << 24}) {
    std::vector<float> host_xb(n), ref_yb(n);
    xpu::buffer<float> device_xb{n}, xpu_yb{n};
    float *host_x{host_xb.data()};
    float *xpu_x = nullptr;
    float *ref_y{ref_yb.data()};
    float *xpu_y{xpu_yb.data()};

    // initialize x
    for (std::size_t i{}; i < n; ++i)
      host_x[i] = static_cast<float>(static_cast<int>(i % 17) - 8);

#if defined(XPU_CUDA)
    xpu::copy_n(device_xb.data(), host_x, n);
    xpu_x = device_xb.data();
#else
    xpu_x = host_x;
#endif

    // run warmup iterations
    measure_ms<saxpy_std>(host_x, ref_y, kAlpha, n, 1);
    measure_ms<saxpy_xpu>(xpu_x, xpu_y, kAlpha, n, 1);

    // measure
    double ref_runtime_ms{
        measure_ms<saxpy_std>(host_x, ref_y, kAlpha, n, kIters)};
    double xpu_runtime_ms{
        measure_ms<saxpy_xpu>(xpu_x, xpu_y, kAlpha, n, kIters)};
    double speedup{ref_runtime_ms / xpu_runtime_ms};

    std::printf("{\"n\":%zu,\"reference_runtime_ms\":%.6f,\"xpu_runtime_ms\":%."
                "6f,\"speedup\":%.3f}\n",
                n, ref_runtime_ms, xpu_runtime_ms, speedup);
  }
  return 0;
}
