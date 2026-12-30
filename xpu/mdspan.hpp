#pragma once

#if defined(__CUDACC__)
  #include <cuda/std/array>
  #include <cuda/std/mdspan>
namespace xpu::detail {
namespace native = cuda::std;
}
#elif __has_include(<mdspan>)
  #include <array>
  #include <mdspan>
namespace xpu::detail {
namespace native = std;
}
#else
  #error "xpu needs <mdspan>: use GCC 16, or Clang 17 with libc++"
#endif

namespace xpu {

using detail::native::dextents;
using detail::native::dynamic_extent;
using detail::native::extents;
using detail::native::layout_left;
using detail::native::layout_right;
using detail::native::layout_stride;
using detail::native::mdspan;

} // namespace xpu
