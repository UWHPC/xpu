# xpu

`xpu` is a header-only C++23 library that brings the style of the standard
parallel algorithms to multi-dimensional grids, on CPUs and on NVIDIA and AMD
GPUs. If you know the standard library, you know xpu.

> **Status:** xpu 1.0 is a rewrite in progress on the `overhaul` branch. It has
> only `mdfor` and `mdfor_each` on the CPU. Use the `v0.1.0` tag for the previous
> library.

## Requirements

- CMake 3.25
- OpenMP
- GCC 16, or Clang 17 with libc++

The GPU backends are not available yet.

## Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

If your default compiler is older than GCC 16, add `-DCMAKE_CXX_COMPILER=g++-16`.
For Clang, add `-DCMAKE_CXX_FLAGS=-stdlib=libc++`. The tests download GoogleTest.

Use `Release` (`-O3`) for the best speed. At `-O2`, GCC does not optimize some
xpu loops well. xpu does not set `-march`. Add `-march=native` to your own flags
for the best speed on one machine.

## Use

```cmake
find_package(xpu 1.0 CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE xpu::xpu)
```

`mdfor` is a loop over many dimensions. This one updates the inner cells of a grid:

```cpp
#include <xpu/xpu.hpp>

const auto policy = xpu::policy{xpu::backend::cpu, xpu::execution::par_unseq};
const auto inner = xpu::domain{{1, 1}, {nx - 1, ny - 1}};

xpu::mdfor(policy, inner, [=](auto i, auto j) {
  out[i, j] = (in[i - 1, j] + in[i + 1, j] + in[i, j - 1] + in[i, j + 1]) / 4;
});
```

OpenMP selects the number of threads. To select it yourself, use
`xpu::backend::cpu_t{.threads = 8}` in place of `xpu::backend::cpu`. To visit all
cells of an `mdspan`, give the `mdspan` in place of the domain.

With `par` and `par_unseq`, the callable must not change its own data, because the
threads can share it. For the best speed, use `auto` for the indices and the
default sizes of `xpu::mdspan`.

The last index changes fastest, so `mdfor` is fastest with `layout_right`, the
default layout of `xpu::mdspan`.

`mdfor_each` gives the elements of an `mdspan` and not the indices:

```cpp
xpu::mdfor_each(policy, view, [](auto& element) { element *= 2; });
```

If the layout has no gaps, it visits the elements in memory order. Use it when the
position of an element does not matter.

A `domain` says where a loop runs. The inner braces tell sizes from ranges:

```cpp
xpu::domain{nx, ny}                             // the full grid, from 0
xpu::domain{{1, 1}, {nx - 1, ny - 1}}           // begins and ends
xpu::domain{{1, 1}, {nx - 1, ny - 1}, {2, 1}}   // begins, ends and steps
```

The end is not included, as in the standard library. For example, `domain{2, 8}`
is a 2 × 8 grid, and `domain{{2}, {8}}` is the indices 2 to 7.

The indices are `std::size_t` by default, as in `std::mdspan`, so use
`std::size_t` for sizes such as `nx`. For negative indices, write the type:
`domain<int, 1>{{-1}, {5}}`.

## License

MIT. See [LICENSE](LICENSE).
