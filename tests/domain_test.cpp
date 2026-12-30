#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <type_traits>
#include <vector>
#include <xpu/domain.hpp>

template <class Domain>
auto indices(const Domain& domain, std::size_t d) {
  using index_type = typename Domain::index_type;
  std::vector<index_type> result;
  for (auto k{index_type{0}}; k < domain.extents().extent(d); ++k) {
    result.push_back(domain.begin[d] + k * domain.step[d]);
  }
  return result;
}

using ints = std::vector<int>;

TEST(domain, covers_a_full_grid_from_zero) {
  const auto grid{xpu::domain{2, 3}};
  EXPECT_EQ(indices(grid, 0), (ints{0, 1}));
  EXPECT_EQ(indices(grid, 1), (ints{0, 1, 2}));
}

TEST(domain, starts_at_begin_and_stops_before_end) {
  const auto grid{xpu::domain{{1, 2}, {4, 5}}};
  EXPECT_EQ(indices(grid, 0), (ints{1, 2, 3}));
  EXPECT_EQ(indices(grid, 1), (ints{2, 3, 4}));
}

TEST(domain, tells_sizes_from_a_range) {
  EXPECT_EQ((xpu::domain{2, 8}.extents()), (xpu::extents{2, 8}));
  EXPECT_EQ((xpu::domain{{2}, {8}}.extents()), (xpu::extents{6}));
}

TEST(domain, follows_the_step) {
  EXPECT_EQ(indices(xpu::domain{{1}, {8}, {3}}, 0), (ints{1, 4, 7}));
  EXPECT_EQ(indices(xpu::domain{{1}, {7}, {3}}, 0), (ints{1, 4}));
  EXPECT_EQ(indices(xpu::domain{{1}, {3}, {9}}, 0), (ints{1}));
}

TEST(domain, is_empty_when_begin_reaches_end) {
  EXPECT_TRUE(indices(xpu::domain{{5}, {5}}, 0).empty());
  EXPECT_TRUE(indices(xpu::domain{{6uz}, {5uz}, {2uz}}, 0).empty());
}

TEST(domain, supports_negative_bounds) {
  EXPECT_EQ(indices(xpu::domain{{-2}, {2}}, 0), (ints{-2, -1, 0, 1}));
}

TEST(domain, does_not_overflow_at_the_largest_index) {
  constexpr auto max{std::numeric_limits<std::size_t>::max()};
  EXPECT_EQ(
      indices(xpu::domain{{max - 8}, {max}, {3}}, 0), (std::vector{max - 8, max - 5, max - 2})
  );
}

TEST(domain, deduces_its_type_from_the_arguments) {
  constexpr auto n{8uz};
  static_assert(std::is_same_v<decltype(xpu::domain{8, 8}), xpu::domain<int, 2>>);
  static_assert(std::is_same_v<decltype(xpu::domain{n, 8}), xpu::domain<std::size_t, 2>>);
  static_assert(std::is_same_v<decltype(xpu::domain{{1}, {n}}), xpu::domain<std::size_t, 1>>);
  static_assert(std::is_same_v<decltype(xpu::domain{{1}, {8}}.step), xpu::unit_step>);
  static_assert(!std::is_same_v<decltype(xpu::domain{{1}, {8}, {1}}.step), xpu::unit_step>);
}

TEST(domain, works_at_compile_time) {
  static_assert(xpu::domain{{1, 1}, {4, 9}}.extents() == xpu::extents{3, 8});
  static_assert(xpu::domain{{1, 1}, {4, 9}, {2, 1}}.extents() == xpu::extents{2, 8});
}

TEST(domain_death, rejects_a_step_that_is_not_positive) {
  EXPECT_DEATH((xpu::domain{{0}, {5}, {0}}.extents()), "step must be positive");
  EXPECT_DEATH((xpu::domain{{0}, {5}, {-1}}.extents()), "step must be positive");
}
