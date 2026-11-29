/**
 * @file map_executor.hpp
 * @brief Running the loop of a map kernel over whole columns, on several threads.
 */
#ifndef PARKIN_CPU_MAP_EXECUTOR_HPP
#define PARKIN_CPU_MAP_EXECUTOR_HPP

#include <cstddef>
#include <span>

#include "parkin/cpu/column_view.hpp"
#include "parkin/cpu/map_plan.hpp"

namespace parkin::cpu {

/** @brief How run_map() divides the work among threads. */
struct MapOptions {
  /// Largest number of threads to use, the calling thread included.
  std::size_t thread_count = 1;
  /// Number of elements a thread takes at a time, rounded up to a multiple of
  /// kMapChunkSize. An array of at most this many elements runs on the
  /// calling thread alone.
  std::size_t block_size = 1;
};

/**
 * @brief Apply the loop of a plan to every element of its input columns.
 *
 * The array is divided into blocks, which the threads take one after another
 * until none is left. The result does not depend on the number of threads or
 * on the block size.
 *
 * @param plan The loop with its numbers of columns, and the element type.
 * @param inputs The plan's input_count() columns, each of @p element_count
 *               elements of its element type.
 * @param outputs The plan's output_count() columns: each @p element_count
 *                adjacent elements, aligned for the element type, that
 *                overlap neither an input nor another output.
 * @param element_count Number of elements in each column.
 * @param options Threads and block size.
 * @throws std::invalid_argument If the plan has no loop, if the numbers of
 *         inputs or outputs are not the plan's, or if the thread count or the
 *         block size is zero.
 * @note The memory behind @p inputs and @p outputs must stay valid and
 *       unmodified by others for the duration of the call; nothing is kept
 *       after it returns.
 */
void run_map(const MapPlan& plan, std::span<const ColumnView> inputs,
             std::span<std::byte* const> outputs, std::size_t element_count,
             const MapOptions& options);

}  // namespace parkin::cpu

#endif  // PARKIN_CPU_MAP_EXECUTOR_HPP
