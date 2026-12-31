# xpu

`xpu` is a header-only C++23 library that brings the style of the standard
parallel algorithms to multi-dimensional grids, on CPUs and on NVIDIA and AMD
GPUs. If you know the standard library, you know xpu.

> **Status:** xpu 1.0 is a rewrite in progress on the `overhaul` branch. It has
> no algorithms yet. Use the `v0.1.0` tag for the previous library.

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
xpu does not set `-march`. Add `-march=native` to your own flags for the best
speed on one machine.

## Use

```cmake
find_package(xpu 1.0 CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE xpu::xpu)
```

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
