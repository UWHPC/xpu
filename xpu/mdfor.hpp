#pragma once

#include <cstddef>
#include <utility>
#include <xpu/detail/cpu/mdfor.hpp>
#include <xpu/domain.hpp>
#include <xpu/mdspan.hpp>
#include <xpu/policy.hpp>

namespace xpu {

template <
    class Backend, class Execution, class IndexType, std::size_t Rank, class Step, class Callable>
void mdfor(
    policy<Backend, Execution> policy, const domain<IndexType, Rank, Step>& domain,
    Callable callable
) {
  detail::mdfor_impl(policy, domain, callable);
}

template <class Policy, class T, class Extents, class Layout, class Accessor, class Callable>
void mdfor(Policy policy, const mdspan<T, Extents, Layout, Accessor>& view, Callable callable) {
  [&]<std::size_t... Dim>(std::index_sequence<Dim...>) {
    const domain<typename Extents::index_type, Extents::rank()> cells{view.extent(Dim)...};
    mdfor(policy, cells, std::move(callable));
  }(std::make_index_sequence<Extents::rank()>{});
}

} // namespace xpu
