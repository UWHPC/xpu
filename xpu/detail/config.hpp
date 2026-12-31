#pragma once

#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIP__)
  #define XPU_HOST_DEVICE __host__ __device__
#else
  #define XPU_HOST_DEVICE
#endif

namespace xpu::detail {

[[noreturn]] inline void fail(const char* message) {
  std::fprintf(stderr, "xpu: %s\n", message);
  std::abort();
}

} // namespace xpu::detail
