/**
 * @file map_kernels.hpp
 * @brief The table of the map kernels compiled into the library.
 *
 * The table lists the kernels. It also lists the coordinate systems that
 * their particles can be given in. It makes the plan that runs a kernel.
 */
#ifndef PARKIN_CPU_MAP_KERNELS_HPP
#define PARKIN_CPU_MAP_KERNELS_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "parkin/cpu/instruction_set.hpp"
#include "parkin/cpu/map_plan.hpp"

namespace parkin::cpu {

/** @brief A kernel that gives one element of each output per element of its inputs. */
enum class MapKernel : std::uint8_t {
  kPairMass,  ///< kernels::PairMass, named "pair_mass".
};

/**
 * @brief A coordinate system that a set of particles can be given in.
 *
 * Each enumerator is named after the system's components. Its value is the
 * position of the system's name in coordinate_system_names().
 */
enum class CoordinateSystem : std::size_t {
  kPxPyPzE,    ///< "px,py,pz,energy"
  kPxPyPzM,    ///< "px,py,pz,mass"
  kPxPyEtaE,   ///< "px,py,eta,energy"
  kPxPyEtaM,   ///< "px,py,eta,mass"
  kPtPhiPzE,   ///< "pt,phi,pz,energy"
  kPtPhiPzM,   ///< "pt,phi,pz,mass"
  kPtEtaPhiE,  ///< "pt,eta,phi,energy"
  kPtEtaPhiM,  ///< "pt,eta,phi,mass"
};

/** @brief Number of coordinate systems. */
inline constexpr std::size_t kCoordinateSystemCount =
    static_cast<std::size_t>(CoordinateSystem::kPtEtaPhiM) + 1;

/**
 * @brief Number of components of a set of particles.
 *
 * A set of particles has the four components of a four-momentum. Each
 * component is one column.
 */
inline constexpr std::size_t kParticleComponentCount = 4;

/** @brief Find a map kernel by name, or nothing when no kernel has that name. */
[[nodiscard]] std::optional<MapKernel> find_map_kernel(std::string_view name) noexcept;

/**
 * @brief Number of the arguments of a map kernel that are sets of particles.
 *
 * Each such argument takes kParticleComponentCount columns. Each one can be
 * given in a coordinate system of its own. A kernel of plain columns has no
 * such argument. For that kernel, the function returns 0.
 */
[[nodiscard]] std::size_t map_kernel_particle_count(MapKernel kernel) noexcept;

/**
 * @brief The names of the coordinate systems a set of particles can be given in.
 *
 * A name lists the components of a system in the order of its columns.
 * Commas separate the components, as in "pt,eta,phi,mass".
 */
[[nodiscard]] std::vector<std::string> coordinate_system_names();

/** @brief Find a coordinate system by name, or nothing when no system has that name. */
[[nodiscard]] std::optional<CoordinateSystem> find_coordinate_system(std::string_view name);

/**
 * @brief The plan that runs a map kernel for an element type and an instruction set.
 *
 * When all sets of particles share one coordinate system, the kernel reads
 * them as they are. Otherwise, the plan has one stage for each set of
 * particles. Each stage converts its set into kernels::CommonCoordinates,
 * one chunk at a time. The kernel then reads the converted sets.
 *
 * @param coordinates The coordinate system of each set of particles that the
 *                    kernel takes, in the order of its arguments.
 * @throws std::invalid_argument If any of these conditions holds:
 *         - the number of coordinate systems differs from the kernel's
 *           number of sets of particles;
 *         - a coordinate system is not one of the enumerators of
 *           CoordinateSystem;
 *         - @p instruction_set is not one of supported_instruction_sets().
 */
[[nodiscard]] MapPlan make_map_plan(MapKernel kernel, std::span<const CoordinateSystem> coordinates,
                                    FloatType float_type, InstructionSet instruction_set);

}  // namespace parkin::cpu

#endif  // PARKIN_CPU_MAP_KERNELS_HPP
