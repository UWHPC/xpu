#include <gtest/gtest.h>
#include <type_traits>
#include <xpu/policy.hpp>

namespace backend = xpu::backend;
namespace execution = xpu::execution;

template <class... Args>
concept makes_policy = requires(Args... args) { xpu::policy{args...}; };

template <class Backend, class Execution, class Policy>
constexpr bool holds(Policy) {
  return std::is_same_v<Policy, xpu::policy<Backend, Execution>>;
}

TEST(policy, deduces_backend_and_execution) {
  constexpr auto p = xpu::policy{backend::cpu, execution::par};
  EXPECT_TRUE((holds<backend::cpu_t, execution::parallel_policy>(p)));
}

TEST(policy, cpu_accepts_every_execution_policy) {
  EXPECT_TRUE((makes_policy<backend::cpu_t, execution::sequenced_policy>));
  EXPECT_TRUE((makes_policy<backend::cpu_t, execution::unsequenced_policy>));
  EXPECT_TRUE((makes_policy<backend::cpu_t, execution::parallel_policy>));
  EXPECT_TRUE((makes_policy<backend::cpu_t, execution::parallel_unsequenced_policy>));
}

TEST(policy, gpu_accepts_only_par_unseq) {
  EXPECT_FALSE((makes_policy<backend::gpu_t, execution::sequenced_policy>));
  EXPECT_FALSE((makes_policy<backend::gpu_t, execution::unsequenced_policy>));
  EXPECT_FALSE((makes_policy<backend::gpu_t, execution::parallel_policy>));
  EXPECT_TRUE((makes_policy<backend::gpu_t, execution::parallel_unsequenced_policy>));
}

TEST(policy, only_gpu_has_a_default_execution) {
  constexpr auto p = xpu::policy{backend::gpu};
  EXPECT_TRUE((holds<backend::gpu_t, execution::parallel_unsequenced_policy>(p)));
  EXPECT_FALSE((makes_policy<backend::cpu_t>));
}

TEST(policy, rejects_wrong_arguments) {
  using par = execution::parallel_policy;
  EXPECT_FALSE((makes_policy<>));
  EXPECT_FALSE((makes_policy<par>));
  EXPECT_FALSE((makes_policy<par, backend::cpu_t>));
  EXPECT_FALSE((makes_policy<backend::cpu_t, int>));
}
