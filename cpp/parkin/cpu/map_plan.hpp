/**
 * @file map_plan.hpp
 * @brief The plan of loops that the map executor runs.
 */
#ifndef PARKIN_CPU_MAP_PLAN_HPP
#define PARKIN_CPU_MAP_PLAN_HPP

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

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

/** @brief Size in bytes of an element of a float type. */
[[nodiscard]] constexpr std::size_t element_size_of(FloatType float_type) noexcept {
  return float_type == FloatType::kFloat32 ? sizeof(float) : sizeof(double);
}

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

/// Largest number of columns that the stages of a plan may write together.
/// Sixteen columns hold three sets of particles in the five common
/// coordinates. In double precision, a chunk of sixteen columns takes 32 KiB
/// of a thread's stack.
inline constexpr std::size_t kMaxStagedColumnCount = 16;

/**
 * @brief The loops that run_map() applies.
 *
 * Without stages, the kernel reads the plan's input columns as they are.
 *
 * With stages, the work has two steps. First, the stages run one after
 * another. The stages share the plan's input columns in order. The first
 * stage reads the first columns. The next stage reads the columns after
 * those, and so on. Each stage writes its own columns into memory on the
 * stack, one chunk at a time. Second, the kernel reads all the columns that
 * the stages wrote, in the order of the stages.
 *
 * A plan is made for one element type and one instruction set: by the table
 * of the kernels compiled into the library (make_map_plan() in
 * map_kernels.hpp), or by map_plan_of() in map_loop.hpp for a kernel of one's
 * own.
 */
struct MapPlan {
  /// The element type of every column the loops read and write.
  FloatType float_type = FloatType::kFloat64;
  /// The loop of the kernel.
  MapLoop kernel{};
  /// The loops that prepare the plan's input columns for the kernel, if any.
  std::vector<MapLoop> stages{};

  /**
   * @brief Number of columns the plan reads.
   *
   * Without stages, it is the number that the kernel reads. With stages, it is
   * the sum of the numbers that the stages read.
   */
  [[nodiscard]] std::size_t input_count() const noexcept {
    if (stages.empty()) {
      return kernel.input_count;
    }
    std::size_t count = 0;
    for (const MapLoop& stage : stages) {
      count += stage.input_count;
    }
    return count;
  }

  /** @brief Number of columns the plan writes. */
  [[nodiscard]] std::size_t output_count() const noexcept { return kernel.output_count; }
};

}  // namespace parkin::cpu

#endif  // PARKIN_CPU_MAP_PLAN_HPP
