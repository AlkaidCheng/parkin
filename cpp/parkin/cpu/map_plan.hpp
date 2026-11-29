/**
 * @file map_plan.hpp
 * @brief What the map executor runs: the loop of a kernel and the columns it reads and writes.
 */
#ifndef PARKIN_CPU_MAP_PLAN_HPP
#define PARKIN_CPU_MAP_PLAN_HPP

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "parkin/cpu/column_view.hpp"

namespace parkin::cpu {

/** @brief The floating-point type of the columns a loop reads and writes. */
enum class FloatType : std::uint8_t {
  kFloat32,
  kFloat64,
};

/** @brief The FloatType of the element type T. */
template <class T>
  requires std::same_as<T, float> || std::same_as<T, double>
inline constexpr FloatType kFloatTypeOf =
    std::same_as<T, float> ? FloatType::kFloat32 : FloatType::kFloat64;

/**
 * @brief A loop that applies one kernel to the elements [begin, end).
 *
 * The arguments are those of map_block() in map_loop.hpp.
 */
using MapBlockFunction = void (*)(const ColumnView* inputs, std::byte* const* outputs,
                                  std::size_t begin, std::size_t end) noexcept;

/**
 * @brief A compiled loop and the numbers of columns it reads and writes.
 *
 * map_loop_of() in map_loop.hpp makes it from the type of a kernel, with the
 * kernel's own numbers of columns.
 */
struct MapLoop {
  /// The loop.
  MapBlockFunction block = nullptr;
  /// Number of columns the loop reads.
  std::size_t input_count = 0;
  /// Number of columns the loop writes.
  std::size_t output_count = 0;
};

/**
 * @brief The loop run_map() applies, and the element type of its columns.
 *
 * A plan is made for one element type and one instruction set: by the table
 * of the kernels compiled into the library (make_map_plan() in
 * map_kernels.hpp), or by map_plan_of() in map_loop.hpp for a kernel of one's
 * own.
 */
struct MapPlan {
  /// The element type of every column the loop reads and writes.
  FloatType float_type = FloatType::kFloat64;
  /// The loop of the kernel.
  MapLoop kernel{};

  /** @brief Number of columns the plan reads. */
  [[nodiscard]] std::size_t input_count() const noexcept { return kernel.input_count; }

  /** @brief Number of columns the plan writes. */
  [[nodiscard]] std::size_t output_count() const noexcept { return kernel.output_count; }
};

}  // namespace parkin::cpu

#endif  // PARKIN_CPU_MAP_PLAN_HPP
