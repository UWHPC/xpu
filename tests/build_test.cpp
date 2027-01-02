#include <gtest/gtest.h>
#include <xpu/xpu.hpp>

TEST(build, openmp_has_simd) {
  constexpr auto openmp_4_0{201307};
  EXPECT_GE(_OPENMP, openmp_4_0);
}
