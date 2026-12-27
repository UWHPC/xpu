#include <gtest/gtest.h>
#include <xpu/xpu.hpp>

TEST(build, openmp_has_simd) { EXPECT_GE(_OPENMP, 201307); } // OpenMP 4.0
