#pragma once

#include <type_traits>

namespace xpu {

namespace backend {

struct cpu_t {};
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

template <class Backend = backend::cpu_t, class Execution = execution::parallel_unsequenced_policy>
  requires is_backend_v<Backend> && is_execution_policy_v<Execution>
struct policy {
  Backend backend{};
  Execution execution{};
};

} // namespace xpu
