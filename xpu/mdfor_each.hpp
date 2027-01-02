#pragma once

#include <type_traits>
#include <utility>
#include <xpu/domain.hpp>
#include <xpu/mdfor.hpp>
#include <xpu/mdspan.hpp>

namespace xpu {

template <class Policy, class T, class Extents, class Layout, class Accessor, class Callable>
void mdfor_each(
    Policy policy, const mdspan<T, Extents, Layout, Accessor>& view, Callable callable
) {
  constexpr auto has_no_gaps{Layout::template mapping<Extents>::is_always_exhaustive()};
  constexpr auto is_plain{std::is_same_v<Accessor, detail::native::default_accessor<T>>};

  if constexpr (has_no_gaps && is_plain) {
    // One loop in memory order.
    const auto data{view.data_handle()};
    const auto count{view.mapping().required_span_size()};
    mdfor(policy, domain{count}, [callable = std::move(callable), data](auto idx) mutable {
      callable(data[idx]);
    });
  } else {
    mdfor(policy, view, [callable = std::move(callable), view](auto... indices) mutable {
      callable(view[indices...]);
    });
  }
}

} // namespace xpu
