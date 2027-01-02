#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <omp.h>
#include <set>
#include <vector>
#include <xpu/mdfor.hpp>

namespace backend = xpu::backend;
namespace execution = xpu::execution;

template <class Execution>
struct mdfor : testing::Test {
  xpu::policy<backend::cpu_t, Execution> policy;
};

using executions = testing::Types<
    execution::sequenced_policy, execution::unsequenced_policy, execution::parallel_policy,
    execution::parallel_unsequenced_policy>;
TYPED_TEST_SUITE(mdfor, executions);

TYPED_TEST(mdfor, visits_each_cell_of_a_full_grid_once) {
  std::vector<int> data(7 * 5 * 3);
  const auto visits{xpu::mdspan{data.data(), 7, 5, 3}};
  xpu::mdfor(this->policy, xpu::domain{7, 5, 3}, [=](auto i, auto j, auto k) {
    visits[i, j, k] += 1;
  });
  EXPECT_EQ(data, std::vector<int>(7 * 5 * 3, 1));
}

TYPED_TEST(mdfor, visits_only_the_cells_of_the_domain) {
  std::vector<int> data(9 * 8);
  const auto visits{xpu::mdspan{data.data(), 9, 8}};
  xpu::mdfor(this->policy, xpu::domain{{1, 2}, {8, 7}, {3, 2}}, [=](auto i, auto j) {
    visits[i, j] += 1;
  });
  for (auto i{0}; i < 9; ++i) {
    for (auto j{0}; j < 8; ++j) {
      const auto inside{i >= 1 && i < 8 && (i - 1) % 3 == 0 && j >= 2 && j < 7 && j % 2 == 0};
      EXPECT_EQ((visits[i, j]), inside ? 1 : 0) << i << ", " << j;
    }
  }
}

TYPED_TEST(mdfor, visits_all_cells_of_an_mdspan) {
  std::vector<int> data(6 * 4);
  const auto visits{xpu::mdspan{data.data(), 6, 4}};
  xpu::mdfor(this->policy, visits, [=](auto i, auto j) { visits[i, j] += 1; });
  EXPECT_EQ(data, std::vector<int>(6 * 4, 1));
}

TYPED_TEST(mdfor, does_nothing_for_an_empty_domain) {
  auto calls{0};
  xpu::mdfor(this->policy, xpu::domain{4, 0}, [&](auto, auto) { ++calls; });
  xpu::mdfor(this->policy, xpu::domain{{5}, {5}}, [&](auto) { ++calls; });
  EXPECT_EQ(calls, 0);
}

TYPED_TEST(mdfor, does_not_overflow_at_the_largest_index) {
  using index = std::uint8_t;
  std::vector<double> line(256);
  std::vector<double> grid(2 * 256);
  std::vector<double> expected(256);
  expected[247] = expected[250] = expected[253] = 1;

  const auto cells{xpu::mdspan{line.data(), 256}};
  const auto last{xpu::domain<index, 1, std::array<index, 1>>{{247}, {255}, {3}}};
  xpu::mdfor(this->policy, last, [=](auto i) { cells[i] += 1; });
  EXPECT_EQ(line, expected);

  const auto rows{xpu::mdspan{grid.data(), 2, 256}};
  const auto last_row{xpu::domain<index, 2, std::array<index, 2>>{{1, 247}, {2, 255}, {1, 3}}};
  xpu::mdfor(this->policy, last_row, [=](auto i, auto j) { rows[i, j] += 1; });
  EXPECT_EQ(std::vector(grid.begin() + 256, grid.end()), expected);
  EXPECT_EQ(std::vector(grid.begin(), grid.begin() + 256), std::vector<double>(256));
}

TYPED_TEST(mdfor, calls_the_callable_once_for_rank_0) {
  auto calls{0};
  xpu::mdfor(this->policy, xpu::domain<int, 0>{}, [&] { ++calls; });
  EXPECT_EQ(calls, 1);

  const auto view{xpu::mdspan<int, xpu::dextents<int, 0>>{&calls}};
  xpu::mdfor(this->policy, view, [&] { ++calls; });
  EXPECT_EQ(calls, 2);
}

TYPED_TEST(mdfor, accepts_a_callable_that_cannot_be_copied) {
  std::vector<double> data(6 * 4);
  const auto cells{xpu::mdspan{data.data(), 6, 4}};
  xpu::mdfor(this->policy, cells, [cells, value = std::make_unique<double>(7)](auto i, auto j) {
    cells[i, j] = *value;
  });
  EXPECT_EQ(data, std::vector<double>(6 * 4, 7));
}

TEST(mdfor_seq, visits_the_cells_in_order) {
  std::vector<std::array<int, 2>> order;
  const auto policy{xpu::policy{backend::cpu, execution::seq}};
  xpu::mdfor(policy, xpu::domain{{0, 1}, {2, 4}}, [&](int i, int j) { order.push_back({i, j}); });
  EXPECT_EQ(
      order, (std::vector<std::array<int, 2>>{{0, 1}, {0, 2}, {0, 3}, {1, 1}, {1, 2}, {1, 3}})
  );
}

TEST(mdfor_par, uses_the_number_of_threads_that_the_user_gives) {
  for (const auto threads : {1, 2, 3}) {
    std::vector<int> owner(12);
    const auto policy{xpu::policy{backend::cpu_t{.threads = threads}, execution::par}};
    xpu::mdfor(policy, xpu::domain{12}, [&](int i) { owner[i] = omp_get_thread_num(); });
    EXPECT_EQ(std::set(owner.begin(), owner.end()).size(), threads);
  }
}

template <std::size_t Size>
struct address_writer {
  const void** addresses;
  std::array<char, Size> data;

  void operator()(std::size_t idx) const { addresses[idx] = this; }
};

TEST(mdfor_par, copies_only_a_small_callable_for_each_thread) {
  const auto policy{xpu::policy{backend::cpu_t{.threads = 4}, execution::par}};
  std::vector<const void*> small(4);
  std::vector<const void*> large(4);
  xpu::mdfor(policy, xpu::domain{4}, address_writer<8>{small.data(), {}});
  xpu::mdfor(policy, xpu::domain{4}, address_writer<100'000>{large.data(), {}});
  EXPECT_EQ(std::set(small.begin(), small.end()).size(), 4);
  EXPECT_EQ(std::set(large.begin(), large.end()).size(), 1);
}
