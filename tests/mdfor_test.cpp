#include <array>
#include <cstddef>
#include <gtest/gtest.h>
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
