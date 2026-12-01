#include "parkin/cpu/map_executor.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "parkin/cpu/map_loop.hpp"
#include "parkin/cpu/thread_pool.hpp"

namespace parkin::cpu {

namespace {

/**
 * @brief Apply a plan with stages to the elements [begin, end).
 *
 * A plan holds the loop of a kernel. A plan can also hold stages. A stage is
 * a loop that runs before the kernel. It prepares columns for the kernel.
 * For example, a stage can convert values into other units or coordinates.
 * run_map() calls this function only for a plan that has stages.
 *
 * An element is one index in every column. Element i of each output depends
 * only on element i of the inputs.
 *
 * The function works on one chunk of kMapChunkSize elements at a time. For
 * each chunk, the stages run one after another. The stages share the plan's
 * input columns in order. The first stage reads the first columns. The next
 * stage reads the columns after those, and so on. A stage reads its columns
 * through stage_inputs.
 *
 * Each stage writes its results into scratch memory on the stack. The stages
 * fill the scratch columns in the same order. A stage writes its columns
 * through stage_outputs.
 *
 * Then the kernel reads all the columns that the stages wrote. It reads them
 * through kernel_inputs. The kernel writes its results into the plan's
 * output columns through kernel_outputs. It writes only the elements of the
 * chunk.
 *
 * The next chunk reuses the same scratch memory. The scratch holds at most
 * kMaxStagedColumnCount columns. In double precision, it takes 32 KiB.
 *
 * @param plan A plan with stages.
 * @param inputs The plan's input columns.
 * @param outputs The plan's output columns. Only the elements [begin, end)
 *                are written.
 * @param begin The first element to compute. It is a multiple of
 *              kMapChunkSize.
 * @param end One past the last element to compute.
 */
void run_staged_block(const MapPlan& plan, const ColumnView* inputs, std::byte* const* outputs,
                      std::size_t begin, std::size_t end) noexcept {
  constexpr std::size_t kColumnSize = kMapChunkSize * sizeof(double);
  const std::size_t element_size = element_size_of(plan.float_type);
  // The scratch is not initialised. The stages write every element that the
  // kernel reads.
  alignas(64) std::array<std::byte, kMaxStagedColumnCount * kColumnSize> scratch;
  std::array<std::byte*, kMaxStagedColumnCount> stage_outputs{};
  std::array<ColumnView, kMaxStagedColumnCount> kernel_inputs{};
  for (std::size_t column = 0; column < plan.kernel.input_count; ++column) {
    stage_outputs[column] = scratch.data() + column * kColumnSize;
    kernel_inputs[column] = {stage_outputs[column], static_cast<std::ptrdiff_t>(element_size)};
  }
  std::array<ColumnView, kMaxStagedColumnCount> stage_inputs{};
  std::array<std::byte*, kMaxStagedColumnCount> kernel_outputs{};
  for (std::size_t chunk_begin = begin; chunk_begin < end; chunk_begin += kMapChunkSize) {
    const std::size_t count = std::min(kMapChunkSize, end - chunk_begin);
    std::size_t first_input = 0;
    std::size_t first_output = 0;
    for (const MapLoop& stage : plan.stages) {
      for (std::size_t column = 0; column < stage.input_count; ++column) {
        const ColumnView& view = inputs[first_input + column];
        stage_inputs[column] = {view.data + static_cast<std::ptrdiff_t>(chunk_begin) * view.stride,
                                view.stride};
      }
      stage.block(stage_inputs.data(), stage_outputs.data() + first_output, 0, count);
      first_input += stage.input_count;
      first_output += stage.output_count;
    }
    for (std::size_t output = 0; output < plan.kernel.output_count; ++output) {
      kernel_outputs[output] = outputs[output] + chunk_begin * element_size;
    }
    plan.kernel.block(kernel_inputs.data(), kernel_outputs.data(), 0, count);
  }
}

/**
 * @brief Refuse a plan whose stages cannot run.
 *
 * Each stage needs a loop. The stages must write exactly as many columns as
 * the kernel reads. A stage may read at most kMaxStagedColumnCount columns.
 * The stages together may write at most kMaxStagedColumnCount columns. The
 * kernel may also write at most kMaxStagedColumnCount columns.
 */
void check_stages(const MapPlan& plan) {
  std::size_t staged_output_count = 0;
  for (const MapLoop& stage : plan.stages) {
    if (stage.block == nullptr) {
      throw std::invalid_argument("run_map: a stage of the plan has no loop");
    }
    if (stage.input_count > kMaxStagedColumnCount) {
      throw std::invalid_argument("run_map: a stage may read at most " +
                                  std::to_string(kMaxStagedColumnCount) + " columns, got " +
                                  std::to_string(stage.input_count));
    }
    staged_output_count += stage.output_count;
  }
  if (staged_output_count > kMaxStagedColumnCount) {
    throw std::invalid_argument("run_map: the stages may write at most " +
                                std::to_string(kMaxStagedColumnCount) + " columns, got " +
                                std::to_string(staged_output_count));
  }
  if (staged_output_count != plan.kernel.input_count) {
    throw std::invalid_argument("run_map: the stages write " + std::to_string(staged_output_count) +
                                " columns, the kernel reads " +
                                std::to_string(plan.kernel.input_count));
  }
  if (plan.kernel.output_count > kMaxStagedColumnCount) {
    throw std::invalid_argument("run_map: a kernel after stages may write at most " +
                                std::to_string(kMaxStagedColumnCount) + " columns, got " +
                                std::to_string(plan.kernel.output_count));
  }
}

}  // namespace

void run_map(const MapPlan& plan, std::span<const ColumnView> inputs,
             std::span<std::byte* const> outputs, std::size_t element_count,
             const MapOptions& options) {
  if (plan.kernel.block == nullptr) {
    throw std::invalid_argument("run_map: the plan has no loop");
  }
  if (!plan.stages.empty()) {
    check_stages(plan);
  }
  if (inputs.size() != plan.input_count()) {
    throw std::invalid_argument("run_map: the plan reads " + std::to_string(plan.input_count()) +
                                " columns, got " + std::to_string(inputs.size()));
  }
  if (outputs.size() != plan.output_count()) {
    throw std::invalid_argument("run_map: the plan writes " + std::to_string(plan.output_count()) +
                                " columns, got " + std::to_string(outputs.size()));
  }
  if (options.thread_count == 0) {
    throw std::invalid_argument("run_map: thread_count must be at least 1");
  }
  if (options.block_size == 0) {
    throw std::invalid_argument("run_map: block_size must be at least 1");
  }
  if (element_count == 0) {
    return;
  }

  // Blocks are whole chunks, so that chunks start at the same elements
  // whatever the block size is. A block size beyond the array is capped
  // first, which keeps the rounding within the range of std::size_t.
  const std::size_t wanted_block_size = std::min(options.block_size, element_count);
  const std::size_t chunks_per_block = (wanted_block_size - 1) / kMapChunkSize + 1;
  const std::size_t block_size = chunks_per_block * kMapChunkSize;
  const std::size_t block_count = (element_count - 1) / block_size + 1;

  const ColumnView* const columns = inputs.data();
  std::byte* const* const targets = outputs.data();
  shared_thread_pool().parallel_for(
      block_count, options.thread_count,
      [&plan, columns, targets, element_count, block_size](std::size_t block) {
        const std::size_t begin = block * block_size;
        const std::size_t end = std::min(element_count, begin + block_size);
        if (plan.stages.empty()) {
          plan.kernel.block(columns, targets, begin, end);
        } else {
          run_staged_block(plan, columns, targets, begin, end);
        }
      });
}

}  // namespace parkin::cpu
