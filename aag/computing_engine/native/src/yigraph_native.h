#pragma once

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define YIGRAPH_EXPORT __declspec(dllexport)
#else
#define YIGRAPH_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

YIGRAPH_EXPORT const char* yigraph_cpu_version();

// Compute unscaled Brandes node betweenness for the selected source vertices.
// offsets/neighbors contain an outgoing CSR graph. The caller applies the same
// normalization and k-sampling scale as NetworkX.
YIGRAPH_EXPORT int yigraph_cpu_betweenness_unweighted(
    std::int64_t vertex_count,
    const std::int64_t* offsets,
    const std::int64_t* neighbors,
    std::int64_t source_count,
    const std::int64_t* sources,
    int endpoints,
    int requested_threads,
    double* output,
    int* actual_threads,
    char* error,
    std::size_t error_capacity);

YIGRAPH_EXPORT int yigraph_cpu_pagerank_unweighted(
    std::int64_t vertex_count,
    const std::int64_t* offsets,
    const std::int64_t* incoming_offsets,
    const std::int64_t* incoming_neighbors,
    double alpha,
    int max_iterations,
    double tolerance,
    int requested_threads,
    double* output,
    int* iterations,
    int* converged,
    int* actual_threads,
    char* error,
    std::size_t error_capacity);

// Select the highest-scoring vertices without materializing a Python mapping.
// Ordering is score-descending and then original vertex index ascending, which
// is equivalent to Python's stable descending sort of an insertion-ordered
// node-to-score mapping for finite values (and +/- infinity). NaN inputs are
// rejected so the caller can preserve the legacy Python behavior via fallback.
YIGRAPH_EXPORT int yigraph_select_topk_stable(
    std::int64_t value_count,
    const double* values,
    std::int64_t requested_k,
    std::int64_t* output_indices,
    double* output_values,
    std::int64_t* output_count,
    char* error,
    std::size_t error_capacity);

YIGRAPH_EXPORT const char* yigraph_cuda_version();

YIGRAPH_EXPORT int yigraph_cuda_pagerank_unweighted(
    std::int64_t vertex_count,
    const std::int64_t* offsets,
    const std::int64_t* incoming_offsets,
    const std::int64_t* incoming_neighbors,
    double alpha,
    int max_iterations,
    double tolerance,
    int device,
    double* output,
    int* iterations,
    int* converged,
    float* graph_h2d_milliseconds,
    std::uint64_t* graph_h2d_bytes,
    float* kernel_milliseconds,
    float* result_d2h_milliseconds,
    std::uint64_t* result_d2h_bytes,
    char* error,
    std::size_t error_capacity);

// Compute unscaled Brandes node betweenness for selected sources on CUDA.
// Sampling and NetworkX-compatible rescaling remain caller-owned so the CPU
// and CUDA implementations consume the exact same source sequence.
YIGRAPH_EXPORT int yigraph_cuda_betweenness_unweighted(
    std::int64_t vertex_count,
    const std::int64_t* offsets,
    const std::int64_t* neighbors,
    std::int64_t source_count,
    const std::int64_t* sources,
    int endpoints,
    int device,
    double* output,
    float* graph_h2d_milliseconds,
    std::uint64_t* graph_h2d_bytes,
    float* kernel_milliseconds,
    float* result_d2h_milliseconds,
    std::uint64_t* result_d2h_bytes,
    char* error,
    std::size_t error_capacity);

}  // extern "C"
