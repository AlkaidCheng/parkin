#include "parkin/cpu/map_kernels.hpp"

#include <stdexcept>
#include <string>

#include <xsimd/xsimd.hpp>

#include "parkin/cpu/map_loop.hpp"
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

/** @brief The plan of any kernel for an element type, with the lanes of one instruction set. */
template <template <class> class LanesOf>
[[nodiscard]] MapPlan plan_of(MapKernel kernel, FloatType float_type) noexcept {
  switch (kernel) {
    case MapKernel::kPairMassPtEtaPhiM:
      return plan_of<kernels::PairMassPtEtaPhiM, LanesOf>(float_type);
  }
  return {};
}

}  // namespace

std::optional<MapKernel> find_map_kernel(std::string_view name) noexcept {
  if (name == "pair_mass_ptetaphim") {
    return MapKernel::kPairMassPtEtaPhiM;
  }
  return std::nullopt;
}

MapPlan make_map_plan(MapKernel kernel, FloatType float_type, InstructionSet instruction_set) {
  switch (instruction_set) {
    case InstructionSet::kScalar:
      return plan_of<ScalarLanes>(kernel, float_type);
    case InstructionSet::kSse2:
#if XSIMD_WITH_SSE2
      return plan_of<Sse2Lanes>(kernel, float_type);
#else
      break;
#endif
    case InstructionSet::kNeon64:
#if XSIMD_WITH_NEON64
      return plan_of<Neon64Lanes>(kernel, float_type);
#else
      break;
#endif
  }
  throw std::invalid_argument("map kernels are not compiled for the instruction set '" +
                              std::string(instruction_set_name(instruction_set)) + "'");
}

}  // namespace parkin::cpu
