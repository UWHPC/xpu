#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <xpu/detail/config.hpp>
#include <xpu/mdspan.hpp>

namespace xpu {

// The step of a domain without steps. GCC at -O2 needs the 1 in the type to use SIMD well.
struct unit_step {
  XPU_HOST_DEVICE constexpr int operator[](std::size_t) const { return 1; }
};

template <class IndexType, std::size_t Rank, class Step = unit_step>
struct domain {
  using index_type = IndexType;
  using array_type = detail::native::array<IndexType, Rank>;

  array_type begin{};
  array_type end{};
  Step step{};

  template <std::integral... Sizes>
    requires(sizeof...(Sizes) == Rank)
  constexpr explicit domain(Sizes... sizes)
      : end{static_cast<IndexType>(sizes)...} {}

  constexpr domain(const array_type& first, const array_type& last, const Step& stride = {})
      : begin{first}
      , end{last}
      , step{stride} {
    for (auto dim{0uz}; dim < Rank; ++dim) {
      if (step[dim] < 1) {
        detail::fail("a domain step must be positive");
      }
    }
  }

  constexpr dextents<IndexType, Rank> extents() const {
    auto sizes{end};
    for (auto dim{0uz}; dim < Rank; ++dim) {
      sizes[dim] = begin[dim] < end[dim] ? (end[dim] - begin[dim] - 1) / step[dim] + 1 : 0;
    }
    return dextents<IndexType, Rank>{sizes};
  }
};

template <std::integral... Sizes>
domain(Sizes...) -> domain<std::common_type_t<Sizes...>, sizeof...(Sizes)>;

template <class Begin, class End, std::size_t Rank>
domain(const Begin (&)[Rank], const End (&)[Rank]) -> domain<std::common_type_t<Begin, End>, Rank>;

template <
    class Begin, class End, class Step, std::size_t Rank,
    class IndexType = std::common_type_t<Begin, End, Step>>
domain(const Begin (&)[Rank], const End (&)[Rank], const Step (&)[Rank])
    -> domain<IndexType, Rank, detail::native::array<IndexType, Rank>>;

} // namespace xpu
