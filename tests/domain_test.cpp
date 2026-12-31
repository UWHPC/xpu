#include <array>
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

using sizes = std::vector<std::size_t>;

TEST(domain, covers_a_full_grid_from_zero) {
  const auto grid{xpu::domain{2, 3}};
  EXPECT_EQ(indices(grid, 0), (sizes{0, 1}));
  EXPECT_EQ(indices(grid, 1), (sizes{0, 1, 2}));
}

TEST(domain, starts_at_begin_and_stops_before_end) {
  const auto grid{xpu::domain{{1, 2}, {4, 5}}};
  EXPECT_EQ(indices(grid, 0), (sizes{1, 2, 3}));
  EXPECT_EQ(indices(grid, 1), (sizes{2, 3, 4}));
}

TEST(domain, tells_sizes_from_a_range) {
  EXPECT_EQ((xpu::domain{2, 8}.extents()), (xpu::extents{2, 8}));
  EXPECT_EQ((xpu::domain{{2}, {8}}.extents()), (xpu::extents{6}));
}

TEST(domain, follows_the_step) {
  EXPECT_EQ(indices(xpu::domain{{1}, {8}, {3}}, 0), (sizes{1, 4, 7}));
  EXPECT_EQ(indices(xpu::domain{{1}, {7}, {3}}, 0), (sizes{1, 4}));
  EXPECT_EQ(indices(xpu::domain{{1}, {3}, {9}}, 0), (sizes{1}));
}

TEST(domain, is_empty_when_begin_reaches_end) {
  EXPECT_TRUE(indices(xpu::domain{{5}, {5}}, 0).empty());
  EXPECT_TRUE(indices(xpu::domain{{6uz}, {5uz}, {2uz}}, 0).empty());
}

TEST(domain, supports_negative_bounds) {
  EXPECT_EQ(indices(xpu::domain<int, 1>{{-2}, {2}}, 0), (std::vector{-2, -1, 0, 1}));
}

TEST(domain, does_not_overflow_at_the_largest_index) {
  constexpr auto max{std::numeric_limits<std::size_t>::max()};
  EXPECT_EQ(
      indices(xpu::domain{{max - 8}, {max}, {3}}, 0), (std::vector{max - 8, max - 5, max - 2})
  );
}

TEST(domain, has_size_t_indices_by_default) {
  static_assert(std::is_same_v<decltype(xpu::domain{8, 8}), xpu::domain<std::size_t, 2>>);
  static_assert(std::is_same_v<decltype(xpu::domain{{1}, {8}}), xpu::domain<std::size_t, 1>>);
  static_assert(std::is_same_v<decltype(xpu::domain{{1}, {8}, {2}})::index_type, std::size_t>);
}

TEST(domain, stores_a_step_only_if_the_user_gives_one) {
  static_assert(std::is_same_v<decltype(xpu::domain{{1}, {8}}.step), xpu::unit_step>);
  static_assert(!std::is_same_v<decltype(xpu::domain{{1}, {8}, {1}}.step), xpu::unit_step>);
}

TEST(domain, works_at_compile_time) {
  static_assert(xpu::domain{{1, 1}, {4, 9}}.extents() == xpu::extents{3, 8});
  static_assert(xpu::domain{{1, 1}, {4, 9}, {2, 1}}.extents() == xpu::extents{2, 8});
}

TEST(domain_death, rejects_a_step_that_is_not_positive) {
  EXPECT_DEATH((xpu::domain{{0}, {5}, {0}}), "step must be positive");
  EXPECT_DEATH((xpu::domain<int, 1, std::array<int, 1>>{{0}, {5}, {-1}}), "step must be positive");
}

TEST(domain_death, rejects_a_size_that_does_not_fit_in_the_index_type) {
  EXPECT_DEATH((xpu::domain{-1, 3}), "size must fit");
  EXPECT_DEATH((xpu::domain<int, 1>{4'000'000'000}), "size must fit");
}
