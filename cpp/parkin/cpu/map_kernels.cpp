#include "parkin/cpu/map_kernels.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <xsimd/xsimd.hpp>

#include "parkin/cpu/map_loop.hpp"
#include "parkin/kernels/coordinates.hpp"
#include "parkin/kernels/pair_mass.hpp"

namespace parkin::cpu {

namespace {

#if XSIMD_WITH_SSE2
template <class T>
using Sse2Lanes = SimdLanes<T, xsimd::sse2>;
#endif

#if XSIMD_WITH_NEON64
template <class T>
using Neon64Lanes = SimdLanes<T, xsimd::neon64>;
#endif

/** @brief The loop of one kernel for an element type, with the lanes of one instruction set. */
template <class Kernel, template <class> class LanesOf>
[[nodiscard]] MapLoop loop_of(FloatType float_type) noexcept {
  switch (float_type) {
    case FloatType::kFloat32:
      return map_loop_of<Kernel, LanesOf<float>>();
    case FloatType::kFloat64:
      return map_loop_of<Kernel, LanesOf<double>>();
  }
  return {};
}

/** @brief The plan of one kernel for an element type, with the lanes of one instruction set. */
template <class Kernel, template <class> class LanesOf>
[[nodiscard]] MapPlan plan_of(FloatType float_type) noexcept {
  return {float_type, loop_of<Kernel, LanesOf>(float_type)};
}

/**
 * @brief Call a function with the type of a coordinate system.
 *
 * The function gets std::type_identity<System>. System is the type in
 * parkin::kernels that @p system names. The call returns what the function
 * returns.
 *
 * @throws std::invalid_argument If @p system is not one of the enumerators.
 */
template <class Function>
[[nodiscard]] decltype(auto) visit_coordinate_system(CoordinateSystem system, Function&& function) {
  using std::type_identity;
  switch (system) {
    case CoordinateSystem::kPxPyPzE:
      return function(type_identity<kernels::PxPyPzE>{});
    case CoordinateSystem::kPxPyPzM:
      return function(type_identity<kernels::PxPyPzM>{});
    case CoordinateSystem::kPxPyEtaE:
      return function(type_identity<kernels::PxPyEtaE>{});
    case CoordinateSystem::kPxPyEtaM:
      return function(type_identity<kernels::PxPyEtaM>{});
    case CoordinateSystem::kPtPhiPzE:
      return function(type_identity<kernels::PtPhiPzE>{});
    case CoordinateSystem::kPtPhiPzM:
      return function(type_identity<kernels::PtPhiPzM>{});
    case CoordinateSystem::kPtEtaPhiE:
      return function(type_identity<kernels::PtEtaPhiE>{});
    case CoordinateSystem::kPtEtaPhiM:
      return function(type_identity<kernels::PtEtaPhiM>{});
  }
  throw std::invalid_argument("unknown coordinate system " +
                              std::to_string(static_cast<std::size_t>(system)));
}

/**
 * @brief The name of a coordinate system.
 *
 * The name lists the system's components in order. Commas separate them.
 */
template <class System>
[[nodiscard]] std::string name_of() {
  static_assert(System::kComponentCount == kParticleComponentCount,
                "a set of particles is given in four components");
  std::string name;
  for (const std::string_view component : System::kComponentNames) {
    if (!name.empty()) {
      name += ',';
    }
    name += component;
  }
  return name;
}

/**
 * @brief The names of the coordinate systems, in the order of CoordinateSystem.
 *
 * The list is made on the first call. Later calls return the same list. A
 * lookup therefore allocates nothing.
 */
[[nodiscard]] const std::vector<std::string>& system_names() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> list;
    list.reserve(kCoordinateSystemCount);
    for (std::size_t position = 0; position < kCoordinateSystemCount; ++position) {
      list.push_back(visit_coordinate_system(
          static_cast<CoordinateSystem>(position),
          []<class System>(std::type_identity<System>) { return name_of<System>(); }));
    }
    return list;
  }();
  return names;
}

/**
 * @brief The plan of a kernel, with the lanes of one instruction set.
 *
 * When all sets of particles share one system, the kernel reads them as they
 * are. Otherwise, the plan has one converting stage for each set.
 */
template <template <class> class LanesOf>
[[nodiscard]] MapPlan plan_of(MapKernel kernel, std::span<const CoordinateSystem> coordinates,
                              FloatType float_type) {
  using Common = kernels::CommonCoordinates;
  const bool is_system_shared =
      std::all_of(coordinates.begin(), coordinates.end(),
                  [&](CoordinateSystem system) { return system == coordinates.front(); });
  switch (kernel) {
    case MapKernel::kPairMass: {
      if (is_system_shared) {
        return {float_type,
                visit_coordinate_system(
                    coordinates.front(), [&]<class System>(std::type_identity<System>) {
                      return loop_of<kernels::PairMass<System, System>, LanesOf>(float_type);
                    })};
      }
      MapPlan plan = plan_of<kernels::PairMass<Common, Common>, LanesOf>(float_type);
      plan.stages.reserve(coordinates.size());
      for (const CoordinateSystem system : coordinates) {
        plan.stages.push_back(
            visit_coordinate_system(system, [&]<class System>(std::type_identity<System>) {
              return loop_of<kernels::ToCommonCoordinates<System>, LanesOf>(float_type);
            }));
      }
      return plan;
    }
  }
  return {};
}

}  // namespace

std::optional<MapKernel> find_map_kernel(std::string_view name) noexcept {
  if (name == "pair_mass") {
    return MapKernel::kPairMass;
  }
  return std::nullopt;
}

std::size_t map_kernel_particle_count(MapKernel kernel) noexcept {
  switch (kernel) {
    case MapKernel::kPairMass:
      return 2;
  }
  return 0;
}

std::vector<std::string> coordinate_system_names() { return system_names(); }

std::optional<CoordinateSystem> find_coordinate_system(std::string_view name) {
  const std::vector<std::string>& names = system_names();
  const auto found = std::find(names.begin(), names.end(), name);
  if (found == names.end()) {
    return std::nullopt;
  }
  return static_cast<CoordinateSystem>(found - names.begin());
}

MapPlan make_map_plan(MapKernel kernel, std::span<const CoordinateSystem> coordinates,
                      FloatType float_type, InstructionSet instruction_set) {
  const std::size_t particle_count = map_kernel_particle_count(kernel);
  if (coordinates.size() != particle_count) {
    throw std::invalid_argument("the kernel takes " + std::to_string(particle_count) +
                                " sets of particles, got the coordinate systems of " +
                                std::to_string(coordinates.size()));
  }
  switch (instruction_set) {
    case InstructionSet::kScalar:
      return plan_of<ScalarLanes>(kernel, coordinates, float_type);
    case InstructionSet::kSse2:
#if XSIMD_WITH_SSE2
      return plan_of<Sse2Lanes>(kernel, coordinates, float_type);
#else
      break;
#endif
    case InstructionSet::kNeon64:
#if XSIMD_WITH_NEON64
      return plan_of<Neon64Lanes>(kernel, coordinates, float_type);
#else
      break;
#endif
  }
  throw std::invalid_argument("map kernels are not compiled for the instruction set '" +
                              std::string(instruction_set_name(instruction_set)) + "'");
}

}  // namespace parkin::cpu
