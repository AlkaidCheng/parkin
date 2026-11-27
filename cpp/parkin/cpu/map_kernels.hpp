/**
 * @file map_kernels.hpp
 * @brief The map kernels compiled into the library, and the plans that run them.
 */
#ifndef PARKIN_CPU_MAP_KERNELS_HPP
#define PARKIN_CPU_MAP_KERNELS_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "parkin/cpu/instruction_set.hpp"
#include "parkin/cpu/map_plan.hpp"

namespace parkin::cpu {

/** @brief A kernel that gives one output element per input element. */
enum class MapKernel : std::uint8_t {
  kPairMassPtEtaPhiM,  ///< kernels::PairMassPtEtaPhiM, named "pair_mass_ptetaphim".
};

/** @brief Find a map kernel by name, or nothing when no kernel has that name. */
[[nodiscard]] std::optional<MapKernel> find_map_kernel(std::string_view name) noexcept;

/**
 * @brief The plan that runs a map kernel for an element type and an instruction set.
 *
 * @throws std::invalid_argument If @p instruction_set is not one of
 *         supported_instruction_sets().
 */
[[nodiscard]] MapPlan make_map_plan(MapKernel kernel, FloatType float_type,
                                    InstructionSet instruction_set);

}  // namespace parkin::cpu

#endif  // PARKIN_CPU_MAP_KERNELS_HPP
