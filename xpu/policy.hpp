#pragma once

#include <type_traits>

namespace xpu {

namespace backend {

struct cpu_t {
  int threads{}; // 0 is the OpenMP default
};
struct gpu_t {};

inline constexpr cpu_t cpu{};
inline constexpr gpu_t gpu{};

} // namespace backend

namespace execution {

struct sequenced_policy {};
struct unsequenced_policy {};
struct parallel_policy {};
struct parallel_unsequenced_policy {};

inline constexpr sequenced_policy seq{};
inline constexpr unsequenced_policy unseq{};
inline constexpr parallel_policy par{};
inline constexpr parallel_unsequenced_policy par_unseq{};

} // namespace execution

template <class T>
struct is_backend : std::false_type {};
template <>
struct is_backend<backend::cpu_t> : std::true_type {};
template <>
struct is_backend<backend::gpu_t> : std::true_type {};

template <class T>
inline constexpr bool is_backend_v = is_backend<T>::value;

template <class T>
struct is_execution_policy : std::false_type {};
template <>
struct is_execution_policy<execution::sequenced_policy> : std::true_type {};
template <>
struct is_execution_policy<execution::unsequenced_policy> : std::true_type {};
template <>
struct is_execution_policy<execution::parallel_policy> : std::true_type {};
template <>
struct is_execution_policy<execution::parallel_unsequenced_policy> : std::true_type {};

template <class T>
inline constexpr bool is_execution_policy_v = is_execution_policy<T>::value;

template <class Backend, class Execution>
struct is_supported_policy : std::false_type {};

template <class Execution>
struct is_supported_policy<backend::cpu_t, Execution> : is_execution_policy<Execution> {};

template <class Execution>
struct is_supported_policy<backend::gpu_t, Execution>
    : std::is_same<Execution, execution::parallel_unsequenced_policy> {};

template <class Backend, class Execution>
inline constexpr bool is_supported_policy_v = is_supported_policy<Backend, Execution>::value;

template <class Backend, class Execution>
  requires is_supported_policy_v<Backend, Execution>
struct policy {
  Backend backend;
  Execution execution{};
};

template <class Backend, class Execution>
  requires is_supported_policy_v<Backend, Execution>
policy(Backend, Execution) -> policy<Backend, Execution>;

policy(backend::gpu_t) -> policy<backend::gpu_t, execution::parallel_unsequenced_policy>;

} // namespace xpu
