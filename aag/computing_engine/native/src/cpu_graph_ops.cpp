#include "yigraph_native.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void set_error(char* error, std::size_t capacity, const std::string& message) {
    if (error == nullptr || capacity == 0) {
        return;
    }
    const std::size_t count = std::min(capacity - 1, message.size());
    std::memcpy(error, message.data(), count);
    error[count] = '\0';
}

int effective_threads(int requested, std::int64_t work_items) {
#ifdef _OPENMP
    int threads = requested > 0 ? requested : omp_get_max_threads();
#else
    int threads = 1;
    (void)requested;
#endif
    if (work_items > 0) {
        threads = std::min<std::int64_t>(threads, work_items);
    }
    return std::max(1, threads);
}

void validate_csr(
    std::int64_t vertex_count,
    const std::int64_t* offsets,
    const std::int64_t* neighbors) {
    if (vertex_count < 0 || offsets == nullptr) {
        throw std::invalid_argument("invalid CSR vertex count or offsets");
    }
    if (offsets[0] != 0) {
        throw std::invalid_argument("CSR offsets must start at zero");
    }
    for (std::int64_t vertex = 0; vertex < vertex_count; ++vertex) {
        if (offsets[vertex + 1] < offsets[vertex]) {
            throw std::invalid_argument("CSR offsets must be monotonic");
        }
    }
    if (offsets[vertex_count] > 0 && neighbors == nullptr) {
        throw std::invalid_argument("CSR neighbors are missing");
    }
}

}  // namespace

extern "C" const char* yigraph_cpu_version() {
#ifdef _OPENMP
    return "yigraph-native-cpu/2 openmp-topk";
#else
    return "yigraph-native-cpu/2 serial-topk";
#endif
}

extern "C" int yigraph_select_topk_stable(
    std::int64_t value_count,
    const double* values,
    std::int64_t requested_k,
    std::int64_t* output_indices,
    double* output_values,
    std::int64_t* output_count,
    char* error,
    std::size_t error_capacity) {
    try {
        if (value_count < 0 || requested_k < 0 ||
            (value_count > 0 && values == nullptr) || output_count == nullptr) {
            throw std::invalid_argument("invalid Top-K input");
        }
        const std::int64_t selected = std::min(value_count, requested_k);
        if (selected > 0 && (output_indices == nullptr || output_values == nullptr)) {
            throw std::invalid_argument("missing Top-K output buffer");
        }
        for (std::int64_t index = 0; index < value_count; ++index) {
            if (std::isnan(values[index])) {
                throw std::domain_error("Top-K contains NaN");
            }
        }

        std::vector<std::int64_t> indices(value_count);
        for (std::int64_t index = 0; index < value_count; ++index) {
            indices[index] = index;
        }
        const auto higher_score_then_index = [values](std::int64_t left,
                                                       std::int64_t right) {
            if (values[left] > values[right]) return true;
            if (values[right] > values[left]) return false;
            return left < right;
        };
        if (selected > 0) {
            std::partial_sort(
                indices.begin(), indices.begin() + selected, indices.end(),
                higher_score_then_index);
            for (std::int64_t rank = 0; rank < selected; ++rank) {
                const std::int64_t index = indices[rank];
                output_indices[rank] = index;
                output_values[rank] = values[index];
            }
        }
        *output_count = selected;
        return 0;
    } catch (const std::exception& exception) {
        set_error(error, error_capacity, exception.what());
        return 1;
    } catch (...) {
        set_error(error, error_capacity, "unknown native Top-K failure");
        return 2;
    }
}

extern "C" int yigraph_cpu_betweenness_unweighted(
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
    std::size_t error_capacity) {
    try {
        validate_csr(vertex_count, offsets, neighbors);
        if (source_count < 0 || (source_count > 0 && sources == nullptr) ||
            output == nullptr) {
            throw std::invalid_argument("invalid betweenness input buffer");
        }
        std::fill(output, output + vertex_count, 0.0);
        const int threads = effective_threads(requested_threads, source_count);
        if (actual_threads != nullptr) {
            *actual_threads = threads;
        }

#pragma omp parallel num_threads(threads) if (threads > 1)
        {
            std::vector<double> local(vertex_count, 0.0);
            std::vector<double> sigma(vertex_count, 0.0);
            std::vector<double> dependency(vertex_count, 0.0);
            std::vector<std::int64_t> distance(vertex_count, -1);
            std::vector<std::int64_t> queue(vertex_count);
            std::vector<std::int64_t> stack(vertex_count);

#pragma omp for schedule(dynamic, 1)
            for (std::int64_t source_index = 0; source_index < source_count;
                 ++source_index) {
                const std::int64_t source = sources[source_index];
                if (source < 0 || source >= vertex_count) {
                    continue;
                }
                std::fill(sigma.begin(), sigma.end(), 0.0);
                std::fill(dependency.begin(), dependency.end(), 0.0);
                std::fill(distance.begin(), distance.end(), -1);

                std::int64_t queue_head = 0;
                std::int64_t queue_tail = 0;
                std::int64_t stack_size = 0;
                queue[queue_tail++] = source;
                distance[source] = 0;
                sigma[source] = 1.0;

                while (queue_head < queue_tail) {
                    const std::int64_t vertex = queue[queue_head++];
                    stack[stack_size++] = vertex;
                    for (std::int64_t edge = offsets[vertex];
                         edge < offsets[vertex + 1]; ++edge) {
                        const std::int64_t neighbor = neighbors[edge];
                        if (neighbor < 0 || neighbor >= vertex_count) {
                            throw std::invalid_argument(
                                "CSR neighbor is outside the vertex range");
                        }
                        if (distance[neighbor] < 0) {
                            distance[neighbor] = distance[vertex] + 1;
                            queue[queue_tail++] = neighbor;
                        }
                        if (distance[neighbor] == distance[vertex] + 1) {
                            sigma[neighbor] += sigma[vertex];
                        }
                    }
                }

                // Walking outgoing shortest-path edges is equivalent to the
                // predecessor-list accumulation in Brandes, but avoids a large
                // per-source vector-of-vectors allocation.
                for (std::int64_t stack_index = stack_size; stack_index-- > 0;) {
                    const std::int64_t vertex = stack[stack_index];
                    double value = 0.0;
                    for (std::int64_t edge = offsets[vertex];
                         edge < offsets[vertex + 1]; ++edge) {
                        const std::int64_t successor = neighbors[edge];
                        if (distance[successor] == distance[vertex] + 1 &&
                            sigma[successor] != 0.0) {
                            value += (sigma[vertex] / sigma[successor]) *
                                     (1.0 + dependency[successor]);
                        }
                    }
                    dependency[vertex] = value;
                    if (vertex != source) {
                        local[vertex] += value + (endpoints ? 1.0 : 0.0);
                    }
                }
                if (endpoints) {
                    local[source] += static_cast<double>(stack_size - 1);
                }
            }

#pragma omp critical(yigraph_betweenness_reduce)
            {
                for (std::int64_t vertex = 0; vertex < vertex_count; ++vertex) {
                    output[vertex] += local[vertex];
                }
            }
        }
        return 0;
    } catch (const std::exception& exception) {
        set_error(error, error_capacity, exception.what());
        return 1;
    } catch (...) {
        set_error(error, error_capacity, "unknown native CPU failure");
        return 2;
    }
}

extern "C" int yigraph_cpu_pagerank_unweighted(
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
    std::size_t error_capacity) {
    try {
        validate_csr(vertex_count, offsets, incoming_neighbors);
        validate_csr(vertex_count, incoming_offsets, incoming_neighbors);
        if (output == nullptr || max_iterations <= 0 || tolerance <= 0.0 ||
            alpha < 0.0 || alpha > 1.0) {
            throw std::invalid_argument("invalid PageRank parameters");
        }
        if (vertex_count == 0) {
            if (iterations != nullptr) *iterations = 0;
            if (converged != nullptr) *converged = 1;
            if (actual_threads != nullptr) *actual_threads = 1;
            return 0;
        }

        const int threads = effective_threads(requested_threads, vertex_count);
        if (actual_threads != nullptr) *actual_threads = threads;
        std::vector<double> rank(vertex_count, 1.0 / vertex_count);
        std::vector<double> next(vertex_count, 0.0);
        bool did_converge = false;
        int completed = 0;
        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            double dangling = 0.0;
#pragma omp parallel for reduction(+ : dangling) num_threads(threads) if (threads > 1)
            for (std::int64_t vertex = 0; vertex < vertex_count; ++vertex) {
                if (offsets[vertex] == offsets[vertex + 1]) {
                    dangling += rank[vertex];
                }
            }
            const double base =
                (1.0 - alpha) / vertex_count + alpha * dangling / vertex_count;
            double error_sum = 0.0;
#pragma omp parallel for reduction(+ : error_sum) num_threads(threads) if (threads > 1)
            for (std::int64_t vertex = 0; vertex < vertex_count; ++vertex) {
                double incoming = 0.0;
                for (std::int64_t edge = incoming_offsets[vertex];
                     edge < incoming_offsets[vertex + 1]; ++edge) {
                    const std::int64_t source = incoming_neighbors[edge];
                    const std::int64_t out_degree =
                        offsets[source + 1] - offsets[source];
                    if (out_degree > 0) {
                        incoming += rank[source] / out_degree;
                    }
                }
                next[vertex] = base + alpha * incoming;
                error_sum += std::abs(next[vertex] - rank[vertex]);
            }
            rank.swap(next);
            completed = iteration + 1;
            if (error_sum < vertex_count * tolerance) {
                did_converge = true;
                break;
            }
        }
        std::copy(rank.begin(), rank.end(), output);
        if (iterations != nullptr) *iterations = completed;
        if (converged != nullptr) *converged = did_converge ? 1 : 0;
        return 0;
    } catch (const std::exception& exception) {
        set_error(error, error_capacity, exception.what());
        return 1;
    } catch (...) {
        set_error(error, error_capacity, "unknown native CPU failure");
        return 2;
    }
}
