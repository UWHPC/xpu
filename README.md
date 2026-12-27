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

The tests download GoogleTest. For Clang, add `-DCMAKE_CXX_FLAGS=-stdlib=libc++`.
xpu does not set `-march`. Add `-march=native` to your own flags for the best
speed on one machine.

## Use

```cmake
find_package(xpu 1.0 CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE xpu::xpu)
```

## License

MIT. See [LICENSE](LICENSE).
