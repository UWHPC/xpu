#pragma once

#include <cstddef>
#include <omp.h>
#include <type_traits>
#include <xpu/domain.hpp>
#include <xpu/policy.hpp>

namespace xpu::detail {

// Up to this size, a copy for each thread costs no measurable time.
inline constexpr auto max_copy_size{4096uz};

// Each thread gets its own copy of a small callable and shares a large one.
template <class Callable>
struct thread_callable {
  static constexpr auto is_small{
      std::is_trivially_copyable_v<Callable> && sizeof(Callable) <= max_copy_size
  };
  std::conditional_t<is_small, Callable, Callable&> callable;
};

template <class Execution, class IndexType, std::size_t Rank, class Step>
void mdfor_impl(
    policy<backend::cpu_t, Execution> policy, const domain<IndexType, Rank, Step>& domain,
    auto& callable, auto... indices
) {
  constexpr auto par_unseq{std::is_same_v<Execution, execution::parallel_unsequenced_policy>};
  constexpr auto par{par_unseq || std::is_same_v<Execution, execution::parallel_policy>};
  constexpr auto simd{par_unseq || std::is_same_v<Execution, execution::unsequenced_policy>};
  constexpr auto dim{sizeof...(indices)};

  if constexpr (dim == Rank) {
    callable(indices...);
  } else {
    const auto begin{domain.begin[dim]};
    const auto step{domain.step[dim]};
    const auto count{domain.extents().extent(dim)};
    // A private copy of visit lets the compiler keep begin and step in registers.
    const auto visit = [=](auto& body, IndexType idx) {
      mdfor_impl(policy, domain, body, indices..., static_cast<IndexType>(begin + idx * step));
    };
    if constexpr (par && dim == 0) {
      auto local{thread_callable<std::remove_reference_t<decltype(callable)>>{callable}};
      const auto threads{
          policy.backend.threads > 0 ? policy.backend.threads : omp_get_max_threads()
      };
      if constexpr (simd && Rank == 1) {
#pragma omp parallel for simd num_threads(threads) firstprivate(visit, local)
        for (auto idx = IndexType{0}; idx < count; ++idx) {
          visit(local.callable, idx);
        }
      } else {
#pragma omp parallel for num_threads(threads) firstprivate(visit, local)
        for (auto idx = IndexType{0}; idx < count; ++idx) {
          visit(local.callable, idx);
        }
      }
    } else if constexpr (simd && dim == Rank - 1) {
#pragma omp simd
      for (auto idx = IndexType{0}; idx < count; ++idx) {
        visit(callable, idx);
      }
    } else {
      for (auto idx{IndexType{0}}; idx < count; ++idx) {
        visit(callable, idx);
      }
    }
  }
}

} // namespace xpu::detail
