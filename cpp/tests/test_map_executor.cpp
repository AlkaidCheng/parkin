/**
 * @file test_map_executor.cpp
 * @brief Tests of running the loops of a plan over whole columns, on several threads.
 */
#include <array>
#include <cstddef>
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
  const parkin::cpu::MapPlan plan = parkin::cpu::make_map_plan(
      parkin::cpu::MapKernel::kPairMassPtEtaPhiM, parkin::cpu::FloatType::kFloat64, scalar);
  CHECK_THROWS_AS(parkin::cpu::run_map(plan, columns, two_outputs, masses.size(), options),
                  std::invalid_argument);
}

}  // namespace
