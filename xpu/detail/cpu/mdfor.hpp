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
    const auto begin{domain.begin[dim]};
    const auto step{domain.step[dim]};
    const auto count{domain.extents().extent(dim)};
    // A private copy of visit lets the compiler keep begin and step in registers.
    const auto visit = [=](auto& body, IndexType idx) {
      mdfor_impl(policy, domain, body, indices..., static_cast<IndexType>(begin + idx * step));
    };
    if constexpr (par && dim == 0) {
      const auto threads{
          policy.backend.threads > 0 ? policy.backend.threads : omp_get_max_threads()
      };
      if constexpr (simd && Rank == 1) {
#pragma omp parallel for simd num_threads(threads) firstprivate(visit)
        for (auto idx = IndexType{0}; idx < count; ++idx) {
          visit(callable, idx);
        }
      } else {
#pragma omp parallel for num_threads(threads) firstprivate(visit)
        for (auto idx = IndexType{0}; idx < count; ++idx) {
          visit(callable, idx);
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
