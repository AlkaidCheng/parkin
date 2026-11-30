/**
 * @file test_map_executor.cpp
 * @brief Tests of running the loops of a plan over whole columns, on several threads.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <xsimd/xsimd.hpp>

#include "parkin/cpu/column_view.hpp"
#include "parkin/cpu/instruction_set.hpp"
#include "parkin/cpu/map_executor.hpp"
#include "parkin/cpu/map_kernels.hpp"
#include "parkin/cpu/map_loop.hpp"
#include "test_support.hpp"

namespace {

using parkin::cpu::ColumnView;
using parkin::cpu::CoordinateSystem;
using parkin::cpu::InstructionSet;
using parkin::cpu::MapOptions;
using parkin::tests::column_of;
using parkin::tests::kernel_columns;
using parkin::tests::kFloatTypeOf;
using parkin::tests::pair_mass_block;
using parkin::tests::pair_masses_by_executor;
using parkin::tests::PairColumns;
using parkin::tests::run_block;
using parkin::tests::run_pair_mass;
using parkin::tests::sample_pairs;
using parkin::tests::SumAndDifference;

/// 39 whole chunks of the map loop and a partial one.
constexpr std::size_t kPairCount = 10007;

TEMPLATE_TEST_CASE("The executor computes what the loop computes over the whole range",
                   "[map_executor]", float, double) {
  const PairColumns<TestType> pairs = sample_pairs<TestType>(kPairCount);
  const std::array<ColumnView, 8> columns = kernel_columns(pairs);

  for (const InstructionSet instruction_set : parkin::cpu::supported_instruction_sets()) {
    CAPTURE(parkin::cpu::instruction_set_name(instruction_set));
    std::vector<TestType> expected(kPairCount);
    run_block(pair_mass_block(kFloatTypeOf<TestType>, instruction_set), columns, expected, 0,
              kPairCount);

    CHECK(pair_masses_by_executor(pairs, instruction_set, MapOptions{1, 4096}) == expected);
  }
}

TEMPLATE_TEST_CASE("A result does not depend on the threads or on the block size", "[map_executor]",
                   float, double) {
  const PairColumns<TestType> pairs = sample_pairs<TestType>(kPairCount);

  for (const InstructionSet instruction_set : parkin::cpu::supported_instruction_sets()) {
    CAPTURE(parkin::cpu::instruction_set_name(instruction_set));
    const std::vector<TestType> expected =
        pair_masses_by_executor(pairs, instruction_set, MapOptions{1, 4096});

    // A block of one element is a single chunk, and one beyond the array is the whole array.
    for (const auto& [thread_count, block_size] :
         {std::pair<std::size_t, std::size_t>{1, 1}, {2, 1}, {3, 1000}, {8, 256}, {33, 100000}}) {
      CAPTURE(thread_count, block_size);
      CHECK(pair_masses_by_executor(pairs, instruction_set, MapOptions{thread_count, block_size}) ==
            expected);
    }
  }
}

TEMPLATE_TEST_CASE("Columns shorter than a chunk, and empty ones, are computed", "[map_executor]",
                   float, double) {
  const MapOptions options{4, 256};
  const PairColumns<TestType> few = sample_pairs<TestType>(5);
  const std::array<ColumnView, 8> columns = kernel_columns(few);
  std::vector<TestType> expected(few.size());
  run_block(pair_mass_block(kFloatTypeOf<TestType>, InstructionSet::kScalar), columns, expected, 0,
            few.size());

  CHECK(pair_masses_by_executor(few, InstructionSet::kScalar, options) == expected);
  CHECK(
      pair_masses_by_executor(sample_pairs<TestType>(0), InstructionSet::kScalar, options).empty());
}

// --- Plans of any kernel ----------------------------------------------------

/** @brief Run SumAndDifference with the executor and check both of its outputs. */
template <class Lanes>
void check_sums_and_differences(const MapOptions& options) {
  using T = typename Lanes::Scalar;
  const std::vector<T> a = parkin::tests::uniform_values<T>(1, kPairCount, -100, 100);
  const std::vector<T> b = parkin::tests::uniform_values<T>(2, kPairCount, -100, 100);
  const std::array<ColumnView, 2> inputs{column_of(a), column_of(b)};
  std::vector<T> sums(kPairCount, T(-1));
  std::vector<T> differences(kPairCount, T(-1));
  const std::array<std::byte*, 2> outputs{reinterpret_cast<std::byte*>(sums.data()),
                                          reinterpret_cast<std::byte*>(differences.data())};

  parkin::cpu::run_map(parkin::cpu::map_plan_of<SumAndDifference, Lanes>(), inputs, outputs,
                       kPairCount, options);

  for (std::size_t index = 0; index < kPairCount; ++index) {
    REQUIRE(sums[index] == a[index] + b[index]);
    REQUIRE(differences[index] == a[index] - b[index]);
  }
}

TEMPLATE_TEST_CASE("The executor runs the plan of any kernel, with each of its outputs",
                   "[map_executor]", float, double) {
  using Scalar = parkin::cpu::ScalarLanes<TestType>;
  using Batch = parkin::cpu::SimdLanes<TestType, xsimd::default_arch>;
  for (const auto& [thread_count, block_size] :
       {std::pair<std::size_t, std::size_t>{1, 4096}, {3, 1000}, {8, 256}}) {
    CAPTURE(thread_count, block_size);
    check_sums_and_differences<Scalar>(MapOptions{thread_count, block_size});
    check_sums_and_differences<Batch>(MapOptions{thread_count, block_size});
  }
}

// --- Plans with stages ------------------------------------------------------

/** @brief A kernel with one input and two outputs: x and x + x. */
struct ValueAndDouble {
  static constexpr std::size_t kInputCount = 1;
  static constexpr std::size_t kOutputCount = 2;

  template <class V>
  [[nodiscard]] std::array<V, kOutputCount> operator()(
      const std::array<V, kInputCount>& values) const noexcept {
    return {values[0], values[0] + values[0]};
  }
};

/** @brief A kernel with four inputs and two outputs: x0 + x2 and x1 + x3. */
struct PairwiseSums {
  static constexpr std::size_t kInputCount = 4;
  static constexpr std::size_t kOutputCount = 2;

  template <class V>
  [[nodiscard]] std::array<V, kOutputCount> operator()(
      const std::array<V, kInputCount>& values) const noexcept {
    return {values[0] + values[2], values[1] + values[3]};
  }
};

/**
 * @brief A plan with two stages and a kernel.
 *
 * ValueAndDouble reads the first input column. SumAndDifference reads the
 * next two. PairwiseSums reads the four columns that the two stages write.
 *
 * The first stage reads one column but writes two. So the second stage
 * starts at the second input column, but at the third scratch column.
 */
template <class Lanes>
[[nodiscard]] parkin::cpu::MapPlan staged_plan() {
  parkin::cpu::MapPlan plan = parkin::cpu::map_plan_of<PairwiseSums, Lanes>();
  plan.stages = {parkin::cpu::map_loop_of<ValueAndDouble, Lanes>(),
                 parkin::cpu::map_loop_of<SumAndDifference, Lanes>()};
  return plan;
}

/**
 * @brief Run staged_plan() with the executor and check both of its outputs.
 *
 * The plan computes x + (a + b) and (x + x) + (a - b). The second column is
 * read with a stride of two elements.
 */
template <class Lanes>
void check_staged_plan(std::size_t count, const MapOptions& options) {
  using T = typename Lanes::Scalar;
  const std::vector<T> x = parkin::tests::uniform_values<T>(1, count, -100, 100);
  const std::vector<T> a = parkin::tests::uniform_values<T>(2, 2 * count, -100, 100);
  const std::vector<T> b = parkin::tests::uniform_values<T>(3, count, -100, 100);
  const ColumnView every_other_a{reinterpret_cast<const std::byte*>(a.data()),
                                 static_cast<std::ptrdiff_t>(2 * sizeof(T))};
  const std::array<ColumnView, 3> inputs{column_of(x), every_other_a, column_of(b)};
  std::vector<T> first(count, T(-1));
  std::vector<T> second(count, T(-1));
  const std::array<std::byte*, 2> outputs{reinterpret_cast<std::byte*>(first.data()),
                                          reinterpret_cast<std::byte*>(second.data())};

  parkin::cpu::run_map(staged_plan<Lanes>(), inputs, outputs, count, options);

  for (std::size_t index = 0; index < count; ++index) {
    REQUIRE(first[index] == x[index] + (a[2 * index] + b[index]));
    REQUIRE(second[index] == (x[index] + x[index]) + (a[2 * index] - b[index]));
  }
}

TEMPLATE_TEST_CASE("The executor runs the stages of a plan, then its kernel", "[map_executor]",
                   float, double) {
  using Scalar = parkin::cpu::ScalarLanes<TestType>;
  using Batch = parkin::cpu::SimdLanes<TestType, xsimd::default_arch>;
  // A block of one element is rounded up to one chunk. A block larger than the
  // array is the whole array.
  for (const auto& [thread_count, block_size] :
       {std::pair<std::size_t, std::size_t>{1, 4096}, {1, 1}, {3, 1000}, {8, 256}, {33, 100000}}) {
    for (const std::size_t count : {kPairCount, std::size_t{5}, std::size_t{0}}) {
      CAPTURE(thread_count, block_size, count);
      check_staged_plan<Scalar>(count, MapOptions{thread_count, block_size});
      check_staged_plan<Batch>(count, MapOptions{thread_count, block_size});
    }
  }
}

TEST_CASE("The executor refuses stages that do not fit the plan", "[map_executor]") {
  using Scalar = parkin::cpu::ScalarLanes<double>;
  constexpr std::size_t kColumnLimit = parkin::cpu::kMaxStagedColumnCount;
  const std::vector<double> values(8, 1.0);
  const std::array<ColumnView, 3> inputs{column_of(values), column_of(values), column_of(values)};
  std::vector<double> first(values.size());
  std::vector<double> second(values.size());
  const std::array<std::byte*, 2> outputs{reinterpret_cast<std::byte*>(first.data()),
                                          reinterpret_cast<std::byte*>(second.data())};
  const auto run = [&](const parkin::cpu::MapPlan& plan) {
    parkin::cpu::run_map(plan, inputs, outputs, values.size(), MapOptions{1, 4096});
  };
  run(staged_plan<Scalar>());

  // A stage without a loop.
  parkin::cpu::MapPlan without_loop = staged_plan<Scalar>();
  without_loop.stages[0].block = nullptr;
  CHECK_THROWS_AS(run(without_loop), std::invalid_argument);

  // Stages that write fewer columns than the kernel reads.
  parkin::cpu::MapPlan short_of_kernel = staged_plan<Scalar>();
  short_of_kernel.stages[1].output_count = 1;
  CHECK_THROWS_AS(run(short_of_kernel), std::invalid_argument);

  // A stage that reads too many columns.
  parkin::cpu::MapPlan wide_input = staged_plan<Scalar>();
  wide_input.stages[0].input_count = kColumnLimit + 1;
  CHECK_THROWS_AS(run(wide_input), std::invalid_argument);
  // Stages that write too many columns.
  parkin::cpu::MapPlan wide_stages = staged_plan<Scalar>();
  wide_stages.stages[0].output_count = kColumnLimit;
  CHECK_THROWS_AS(run(wide_stages), std::invalid_argument);
  // A kernel after stages that writes too many columns.
  parkin::cpu::MapPlan wide_kernel = staged_plan<Scalar>();
  wide_kernel.kernel.output_count = kColumnLimit + 1;
  CHECK_THROWS_AS(run(wide_kernel), std::invalid_argument);
}

// --- Particles in different coordinate systems ----------------------------

/**
 * @brief Pairs of particles in two coordinate systems.
 *
 * The first particle of each pair is given in (pt, eta, phi, mass). The
 * second is given in (px, py, pz, energy).
 */
template <class T>
struct MixedPairs {
  std::vector<T> pt;
  std::vector<T> eta;
  std::vector<T> phi;
  std::vector<T> mass;
  std::vector<T> px;
  std::vector<T> py;
  std::vector<T> pz;
  std::vector<T> energy;

  [[nodiscard]] std::size_t size() const noexcept { return pt.size(); }

  [[nodiscard]] std::array<ColumnView, 8> columns() const noexcept {
    return {column_of(pt), column_of(eta), column_of(phi), column_of(mass),
            column_of(px), column_of(py),  column_of(pz),  column_of(energy)};
  }
};

/**
 * @brief The sample pairs as MixedPairs.
 *
 * The second particle of each pair is converted into (px, py, pz, energy).
 */
template <class T>
[[nodiscard]] MixedPairs<T> mixed_pairs(std::size_t count) {
  const PairColumns<T> pairs = sample_pairs<T>(count);
  MixedPairs<T> mixed{pairs.pt1, pairs.eta1, pairs.phi1, pairs.mass1, {}, {}, {}, {}};
  for (std::size_t index = 0; index < count; ++index) {
    const auto pt = static_cast<double>(pairs.pt2[index]);
    const auto eta = static_cast<double>(pairs.eta2[index]);
    const auto phi = static_cast<double>(pairs.phi2[index]);
    const auto mass = static_cast<double>(pairs.mass2[index]);
    const double pz = pt * std::sinh(eta);
    mixed.px.push_back(static_cast<T>(pt * std::cos(phi)));
    mixed.py.push_back(static_cast<T>(pt * std::sin(phi)));
    mixed.pz.push_back(static_cast<T>(pz));
    mixed.energy.push_back(static_cast<T>(std::sqrt(mass * mass + pt * pt + pz * pz)));
  }
  return mixed;
}

/** @brief The coordinate systems of the two particles of a mixed pair. */
[[nodiscard]] constexpr std::array<CoordinateSystem, 2> mixed_systems() noexcept {
  return {CoordinateSystem::kPtEtaPhiM, CoordinateSystem::kPxPyPzE};
}

/** @brief The mass of every mixed pair, computed by the map executor. */
template <class T>
[[nodiscard]] std::vector<T> mixed_masses_by_executor(const MixedPairs<T>& pairs,
                                                      InstructionSet instruction_set,
                                                      const MapOptions& options) {
  const parkin::cpu::MapPlan plan = parkin::cpu::make_map_plan(
      parkin::cpu::MapKernel::kPairMass, mixed_systems(), kFloatTypeOf<T>, instruction_set);
  const std::array<ColumnView, 8> columns = pairs.columns();
  std::vector<T> masses(pairs.size());
  std::byte* const output = reinterpret_cast<std::byte*>(masses.data());
  parkin::cpu::run_map(plan, columns, std::span(&output, 1), masses.size(), options);
  return masses;
}

/// The largest difference allowed between two squared masses of one pair.
/// The first comes from the pair given in one coordinate system. The second
/// comes from the same pair given in two systems. The bound is in units of
/// eps (E1 + E2)^2.
///
/// Each squared mass lies within 16 of these units of the exact value for its
/// own rounded components. The largest difference measured was 5.7. It was
/// measured with Apple's and GNU's math libraries, on 64-bit Arm and on
/// x86-64. The bound is twice that value, rounded up.
constexpr double kMixedSquaredBound = 12;

TEMPLATE_TEST_CASE("A pair in two systems has the mass of the same pair in one", "[map_executor]",
                   float, double) {
  const PairColumns<TestType> pairs = sample_pairs<TestType>(kPairCount);
  const MixedPairs<TestType> mixed = mixed_pairs<TestType>(kPairCount);
  const double epsilon = std::numeric_limits<TestType>::epsilon();

  for (const InstructionSet instruction_set : parkin::cpu::supported_instruction_sets()) {
    CAPTURE(parkin::cpu::instruction_set_name(instruction_set));
    const MapOptions options{1, 4096};
    const std::vector<TestType> in_one = pair_masses_by_executor(pairs, instruction_set, options);
    const std::vector<TestType> in_two = mixed_masses_by_executor(mixed, instruction_set, options);
    double largest = 0;
    for (std::size_t index = 0; index < kPairCount; ++index) {
      const auto pt1 = static_cast<double>(pairs.pt1[index]);
      const auto eta1 = static_cast<double>(pairs.eta1[index]);
      const auto mass1 = static_cast<double>(pairs.mass1[index]);
      const double momentum1 = pt1 * std::cosh(eta1);
      const double total_energy = std::sqrt(mass1 * mass1 + momentum1 * momentum1) +
                                  static_cast<double>(mixed.energy[index]);
      const auto one = static_cast<double>(in_one[index]);
      const auto two = static_cast<double>(in_two[index]);
      largest = std::max(largest, std::abs(one * std::abs(one) - two * std::abs(two)) /
                                      (epsilon * total_energy * total_energy));
    }
    CHECK(largest <= kMixedSquaredBound);
  }
}

TEST_CASE("The executor refuses what it cannot run", "[map_executor]") {
  const PairColumns<double> pairs = sample_pairs<double>(8);
  const std::array<ColumnView, 8> columns = kernel_columns(pairs);
  std::vector<double> masses(pairs.size());
  const MapOptions options{1, 4096};
  const InstructionSet scalar = InstructionSet::kScalar;

  // A missing column, no thread, a block of no element.
  CHECK_THROWS_AS(run_pair_mass<double>(std::span(columns).first(7), masses, scalar, options),
                  std::invalid_argument);
  CHECK_THROWS_AS(run_pair_mass<double>(columns, masses, scalar, MapOptions{0, 4096}),
                  std::invalid_argument);
  CHECK_THROWS_AS(run_pair_mass<double>(columns, masses, scalar, MapOptions{1, 0}),
                  std::invalid_argument);

  // A plan without a loop, and outputs other than the plan's.
  std::byte* const output = reinterpret_cast<std::byte*>(masses.data());
  const std::array<std::byte*, 2> two_outputs{output, output};
  CHECK_THROWS_AS(parkin::cpu::run_map(parkin::cpu::MapPlan{}, {}, {}, masses.size(), options),
                  std::invalid_argument);
  const parkin::cpu::MapPlan plan =
      parkin::tests::pair_mass_plan(parkin::cpu::FloatType::kFloat64, scalar);
  CHECK_THROWS_AS(parkin::cpu::run_map(plan, columns, two_outputs, masses.size(), options),
                  std::invalid_argument);
}

}  // namespace
