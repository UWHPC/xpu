#pragma once

#include <cstddef>
#include <omp.h>
#include <type_traits>
#include <xpu/domain.hpp>
#include <xpu/policy.hpp>

namespace xpu::detail {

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
    const auto end{domain.end[dim]};
    const auto step{domain.step[dim]};
    if constexpr (par && dim == 0) {
      const auto threads{
          policy.backend.threads > 0 ? policy.backend.threads : omp_get_max_threads()
      };
#pragma omp parallel for num_threads(threads)
      for (auto idx = domain.begin[dim]; idx < end; idx += step) {
        mdfor_impl(policy, domain, callable, idx);
      }
    } else if constexpr (simd && dim == Rank - 1) {
#pragma omp simd
      for (auto idx = domain.begin[dim]; idx < end; idx += step) {
        callable(indices..., idx);
      }
    } else {
      for (auto idx{domain.begin[dim]}; idx < end; idx += step) {
        mdfor_impl(policy, domain, callable, indices..., idx);
      }
    }
  }
}

} // namespace xpu::detail
