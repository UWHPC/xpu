#include <algorithm>
#include <array>
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <numeric>
#include <omp.h>
#include <set>
#include <vector>
#include <xpu/mdfor_each.hpp>

namespace backend = xpu::backend;
namespace execution = xpu::execution;

template <class Execution>
struct mdfor_each : testing::Test {
  xpu::policy<backend::cpu_t, Execution> policy;
};

using executions = testing::Types<
    execution::sequenced_policy, execution::unsequenced_policy, execution::parallel_policy,
    execution::parallel_unsequenced_policy>;
TYPED_TEST_SUITE(mdfor_each, executions);

using grid = xpu::dextents<std::size_t, 2>;

// Element idx is at data[2 * idx], so a loop over the plain data is wrong.
struct every_second_accessor {
  using element_type = int;
  using reference = int&;
  using data_handle_type = int*;
  using offset_policy = every_second_accessor;

  constexpr reference access(int* data, std::size_t idx) const { return data[2 * idx]; }
  constexpr int* offset(int* data, std::size_t idx) const { return data + 2 * idx; }
};

// A symmetric matrix: (row, col) and (col, row) are the same element.
struct layout_symmetric {
  template <class Extents>
  struct mapping {
    using extents_type = Extents;
    using index_type = typename Extents::index_type;
    using size_type = typename Extents::size_type;
    using rank_type = typename Extents::rank_type;
    using layout_type = layout_symmetric;

    Extents sizes;

    constexpr const Extents& extents() const { return sizes; }
    constexpr index_type required_span_size() const {
      return sizes.extent(0) * (sizes.extent(0) + 1) / 2;
    }
    constexpr index_type operator()(index_type row, index_type col) const {
      const auto large{std::max(row, col)};
      return large * (large + 1) / 2 + std::min(row, col);
    }

    static constexpr bool is_always_unique() { return false; }
    static constexpr bool is_always_exhaustive() { return true; }
    static constexpr bool is_always_strided() { return false; }
    static constexpr bool is_unique() { return false; }
    static constexpr bool is_exhaustive() { return true; }
    static constexpr bool is_strided() { return false; }

    friend constexpr bool operator==(const mapping&, const mapping&) = default;
  };
};

TYPED_TEST(mdfor_each, changes_a_shared_element_once) {
  std::vector<int> data(10);
  const auto symmetric{layout_symmetric::mapping<grid>{grid{4, 4}}};
  const auto view{xpu::mdspan<int, grid, layout_symmetric>{data.data(), symmetric}};
  xpu::mdfor_each(this->policy, view, [](int& element) { element += 1; });
  EXPECT_EQ(data, std::vector<int>(10, 1));
}

TYPED_TEST(mdfor_each, changes_each_element_once) {
  std::vector<int> data(7 * 5 * 3, 1);
  xpu::mdfor_each(this->policy, xpu::mdspan{data.data(), 7, 5, 3}, [](int& element) {
    element += 1;
  });
  EXPECT_EQ(data, std::vector<int>(7 * 5 * 3, 2));
}

TYPED_TEST(mdfor_each, supports_layout_left) {
  std::vector<int> data(6 * 4, 1);
  const auto view{xpu::mdspan<int, grid, xpu::layout_left>{data.data(), 6, 4}};
  xpu::mdfor_each(this->policy, view, [](int& element) { element += 1; });
  EXPECT_EQ(data, std::vector<int>(6 * 4, 2));
}

TYPED_TEST(mdfor_each, does_not_change_the_gaps_of_a_strided_view) {
  std::vector<int> data(3 * 4);
  const auto every_second{
      xpu::layout_stride::mapping<grid>{grid{3, 2}, std::array<std::size_t, 2>{4, 2}}
  };
  const auto view{xpu::mdspan<int, grid, xpu::layout_stride>{data.data(), every_second}};
  xpu::mdfor_each(this->policy, view, [](int& element) { element += 1; });
  EXPECT_EQ(data, (std::vector{1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0}));
}

TYPED_TEST(mdfor_each, uses_the_accessor_of_the_view) {
  std::vector<int> data(8);
  const auto view{
      xpu::mdspan<int, grid, xpu::layout_right, every_second_accessor>{data.data(), 2, 2}
  };
  xpu::mdfor_each(this->policy, view, [](int& element) { element += 1; });
  EXPECT_EQ(data, (std::vector{1, 0, 1, 0, 1, 0, 1, 0}));
}

TYPED_TEST(mdfor_each, does_nothing_for_an_empty_view) {
  auto calls{0};
  const auto view{xpu::mdspan<int, grid>{&calls, 4, 0}};
  xpu::mdfor_each(this->policy, view, [&](int&) { ++calls; });
  EXPECT_EQ(calls, 0);
}

TYPED_TEST(mdfor_each, visits_the_one_element_of_rank_0) {
  auto value{1};
  const auto view{xpu::mdspan<int, xpu::dextents<int, 0>>{&value}};
  xpu::mdfor_each(this->policy, view, [](int& element) { element += 1; });
  EXPECT_EQ(value, 2);
}

TYPED_TEST(mdfor_each, accepts_a_callable_that_cannot_be_copied) {
  std::vector<double> data(6 * 4);
  const auto view{xpu::mdspan{data.data(), 6, 4}};
  xpu::mdfor_each(this->policy, view, [value = std::make_unique<double>(7)](double& element) {
    element = *value;
  });
  EXPECT_EQ(data, std::vector<double>(6 * 4, 7));
}

TEST(mdfor_each_seq, visits_the_elements_in_memory_order) {
  std::vector<int> data(6);
  std::iota(data.begin(), data.end(), 0);
  const auto policy{xpu::policy{backend::cpu, execution::seq}};
  const auto view{xpu::mdspan<int, grid, xpu::layout_left>{data.data(), 2, 3}};
  std::vector<int> order;
  xpu::mdfor_each(policy, view, [&](int element) { order.push_back(element); });
  EXPECT_EQ(order, data);
}

TEST(mdfor_each_par, divides_all_elements_and_not_only_the_first_dimension) {
  std::vector<int> owner(2 * 6);
  const auto policy{xpu::policy{backend::cpu_t{.threads = 4}, execution::par}};
  xpu::mdfor_each(policy, xpu::mdspan{owner.data(), 2, 6}, [](int& element) {
    element = omp_get_thread_num();
  });
  EXPECT_EQ(std::set(owner.begin(), owner.end()).size(), 4);
}
