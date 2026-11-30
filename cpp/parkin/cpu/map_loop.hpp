/**
 * @file map_loop.hpp
 * @brief The loop that applies a map kernel to a range of elements.
 *
 * A map kernel gives one element of each of its outputs per input element.
 * The kernel is a formula on values; this file supplies the loads, the stores
 * and the loop, once for scalars and once for the SIMD batches of an
 * instruction set.
 */
#ifndef PARKIN_CPU_MAP_LOOP_HPP
#define PARKIN_CPU_MAP_LOOP_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include <xsimd/xsimd.hpp>

#include "parkin/cpu/column_view.hpp"
#include "parkin/cpu/map_plan.hpp"

/**
 * @brief Marks a function into which every call it makes is inlined.
 *
 * A kernel is made of small function templates. GCC leaves some of them as
 * calls inside the loop. Each such call passes its vector arguments through
 * memory. MSVC decides by itself which calls to inline. Its own
 * [[msvc::flatten]] is not used.
 */
#if defined(__GNUC__) || defined(__clang__)
#define PARKIN_FLATTEN [[gnu::flatten]]
#else
#define PARKIN_FLATTEN
#endif

namespace parkin::cpu {

/**
 * @brief Number of elements a map loop handles at a time.
 *
 * A column that cannot be loaded in place is copied into scratch memory on
 * the stack, one chunk at a time. A chunk of one double column takes 2 KiB.
 * A kernel that reads ten columns and writes one needs 22 KiB of scratch.
 * macOS gives a secondary thread a stack of 512 KiB (Table 2-1 of
 * https://developer.apple.com/library/archive/documentation/Cocoa/Conceptual/Multithreading/CreatingThreads/CreatingThreads.html).
 * That is the smallest default of any system, and 22 KiB is a small part of
 * it.
 *
 * Chunks start at multiples of this size counted from the first element of
 * the whole array, and the size is a multiple of every vector width. The
 * vector an element is computed in therefore depends on its index alone, not
 * on how the array is divided among threads. That matters because xsimd's
 * sine picks its range reduction from the largest argument in the vector
 * (trigo_reducer::reduce in
 * https://github.com/xtensor-stack/xsimd/blob/14.3.0/include/xsimd/arch/common/xsimd_common_trigo.hpp),
 * so the last bit of an element's result can depend on its neighbours.
 */
inline constexpr std::size_t kMapChunkSize = 256;

/** @brief Loads and stores for a loop that handles one element at a time. */
template <class T>
struct ScalarLanes {
  using Scalar = T;
  using Vector = T;
  static constexpr std::size_t kLaneCount = 1;

  [[nodiscard]] static Vector load(const T* source) noexcept { return *source; }
  static void store(Vector value, T* target) noexcept { *target = value; }
};

/** @brief Loads and stores for a loop that handles one xsimd batch at a time. */
template <class T, class Arch>
struct SimdLanes {
  using Scalar = T;
  using Vector = xsimd::batch<T, Arch>;
  static constexpr std::size_t kLaneCount = Vector::size;

  [[nodiscard]] static Vector load(const T* source) noexcept {
    return Vector::load_unaligned(source);
  }
  static void store(const Vector& value, T* target) noexcept { value.store_unaligned(target); }
};

namespace detail {

/** @brief Whether the elements of a column are adjacent and aligned for T. */
template <class T>
[[nodiscard]] bool is_loadable_in_place(const ColumnView& column) noexcept {
  return column.stride == static_cast<std::ptrdiff_t>(sizeof(T)) &&
         reinterpret_cast<std::uintptr_t>(column.data) % alignof(T) == 0;
}

/** @brief Copy @p count elements of a column, starting at @p first, to adjacent memory. */
template <class T>
void copy_column(const std::byte* first, std::ptrdiff_t stride, std::size_t count,
                 T* target) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    std::memcpy(target + i, first + static_cast<std::ptrdiff_t>(i) * stride, sizeof(T));
  }
}

/** @brief The vectors that start @p offset elements into each source. */
template <class Lanes, std::size_t... Index>
[[nodiscard]] std::array<typename Lanes::Vector, sizeof...(Index)> load_vectors(
    const std::array<const typename Lanes::Scalar*, sizeof...(Index)>& sources, std::size_t offset,
    std::index_sequence<Index...> /*indices*/) noexcept {
  return {Lanes::load(sources[Index] + offset)...};
}

}  // namespace detail

/**
 * @brief Apply a map kernel to the elements [begin, end) of its input columns.
 *
 * Whole chunks are loaded in place from columns that allow it and stored
 * straight to the outputs. Other columns, and the last chunk when it is
 * partial, go through scratch memory on the stack; a partial chunk is padded
 * to a whole vector with copies of its last element, so every element is
 * computed by the same vector code.
 *
 * @tparam Kernel A kernel with the constants kInputCount and kOutputCount and
 *                a call operator that takes an array of kInputCount values
 *                and returns an array of kOutputCount values.
 * @tparam Lanes ScalarLanes or SimdLanes for the element type.
 * @param inputs Kernel::kInputCount columns of at least @p end elements.
 * @param outputs Kernel::kOutputCount pointers, each to adjacent elements of
 *                the element type, aligned for it, of which [begin, end) are
 *                written. An output must overlap neither an input nor
 *                another output.
 * @param begin First element to compute, a multiple of kMapChunkSize.
 * @param end One past the last element to compute.
 */
template <class Kernel, class Lanes>
PARKIN_FLATTEN void map_block(const ColumnView* inputs, std::byte* const* outputs,
                              std::size_t begin, std::size_t end) noexcept {
  using T = typename Lanes::Scalar;
  constexpr std::size_t kInputCount = Kernel::kInputCount;
  constexpr std::size_t kOutputCount = Kernel::kOutputCount;
  constexpr std::size_t kLaneCount = Lanes::kLaneCount;
  static_assert(kMapChunkSize % kLaneCount == 0, "a chunk must hold a whole number of vectors");

  // The scratch is not initialised. Every element is written before it is
  // read. A stage enters this loop once per chunk, and clearing the scratch on
  // every entry would cost too much time.
  std::array<std::array<T, kMapChunkSize>, kInputCount> input_scratch;
  std::array<std::array<T, kMapChunkSize>, kOutputCount> output_scratch;
  std::array<const T*, kInputCount> sources{};
  std::array<T*, kOutputCount> targets{};

  for (std::size_t chunk_begin = begin; chunk_begin < end; chunk_begin += kMapChunkSize) {
    const std::size_t count = std::min(kMapChunkSize, end - chunk_begin);
    const bool is_whole_chunk = count == kMapChunkSize;
    const std::size_t padded_count = (count + kLaneCount - 1) / kLaneCount * kLaneCount;

    for (std::size_t column = 0; column < kInputCount; ++column) {
      const ColumnView& view = inputs[column];
      const std::byte* first = view.data + static_cast<std::ptrdiff_t>(chunk_begin) * view.stride;
      if (is_whole_chunk && detail::is_loadable_in_place<T>(view)) {
        sources[column] = reinterpret_cast<const T*>(first);
        continue;
      }
      T* scratch = input_scratch[column].data();
      detail::copy_column(first, view.stride, count, scratch);
      std::fill(scratch + count, scratch + padded_count, scratch[count - 1]);
      sources[column] = scratch;
    }

    for (std::size_t output = 0; output < kOutputCount; ++output) {
      targets[output] = is_whole_chunk ? reinterpret_cast<T*>(outputs[output]) + chunk_begin
                                       : output_scratch[output].data();
    }
    for (std::size_t offset = 0; offset < padded_count; offset += kLaneCount) {
      const std::array<typename Lanes::Vector, kOutputCount> results = Kernel{}(
          detail::load_vectors<Lanes>(sources, offset, std::make_index_sequence<kInputCount>{}));
      for (std::size_t output = 0; output < kOutputCount; ++output) {
        Lanes::store(results[output], targets[output] + offset);
      }
    }
    if (!is_whole_chunk) {
      for (std::size_t output = 0; output < kOutputCount; ++output) {
        std::memcpy(outputs[output] + chunk_begin * sizeof(T), output_scratch[output].data(),
                    count * sizeof(T));
      }
    }
  }
}

/**
 * @brief The loop of a map kernel with the lanes of one instruction set, and
 *        the kernel's numbers of input and output columns.
 *
 * @tparam Kernel A kernel, as map_block() takes it.
 * @tparam Lanes ScalarLanes or SimdLanes for the element type.
 */
template <class Kernel, class Lanes>
[[nodiscard]] constexpr MapLoop map_loop_of() noexcept {
  return {&map_block<Kernel, Lanes>, Kernel::kInputCount, Kernel::kOutputCount};
}

/**
 * @brief The plan that runs a map kernel with the lanes of one instruction set.
 *
 * The element type and the numbers of columns come from @p Kernel and
 * @p Lanes, so the plan agrees with its loop.
 *
 * @tparam Kernel A kernel, as map_block() takes it.
 * @tparam Lanes ScalarLanes or SimdLanes for float or double.
 */
template <class Kernel, class Lanes>
[[nodiscard]] MapPlan map_plan_of() noexcept {
  return {kFloatTypeOf<typename Lanes::Scalar>, map_loop_of<Kernel, Lanes>()};
}

}  // namespace parkin::cpu

#endif  // PARKIN_CPU_MAP_LOOP_HPP
