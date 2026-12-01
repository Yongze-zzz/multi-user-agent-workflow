#include "yigraph_native.h"

// Built with --default-stream=per-thread so independent YiGraph GPU executor
// workers do not collapse back onto CUDA's process-wide legacy default stream.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void set_error(char* error, std::size_t capacity, const std::string& message) {
    if (error == nullptr || capacity == 0) return;
    const std::size_t count = std::min(capacity - 1, message.size());
    std::memcpy(error, message.data(), count);
    error[count] = '\0';
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::ostringstream message;
    message << operation << ": " << cudaGetErrorString(status);
    throw std::runtime_error(message.str());
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : pointer_(nullptr) {
        if (count > 0) {
            check_cuda(cudaMalloc(&pointer_, count * sizeof(T)), "cudaMalloc");
        }
    }
    ~DeviceBuffer() { if (pointer_ != nullptr) cudaFree(pointer_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() { return pointer_; }
    const T* get() const { return pointer_; }

private:
    T* pointer_;
};

__global__ void initialize_rank(double* rank, std::int64_t count, double value) {
    const std::int64_t vertex =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vertex < count) rank[vertex] = value;
}

__global__ void dangling_sum(
    const std::int64_t* offsets,
    const double* rank,
    std::int64_t count,
    double* sum) {
    const std::int64_t vertex =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vertex < count && offsets[vertex] == offsets[vertex + 1]) {
        atomicAdd(sum, rank[vertex]);
    }
}

__global__ void pagerank_pull(
    const std::int64_t* outgoing_offsets,
    const std::int64_t* incoming_offsets,
    const std::int64_t* incoming_neighbors,
    const double* rank,
    double* next,
    const double* dangling,
    std::int64_t count,
    double alpha) {
    const std::int64_t vertex =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vertex >= count) return;
    double incoming = 0.0;
    for (std::int64_t edge = incoming_offsets[vertex];
         edge < incoming_offsets[vertex + 1]; ++edge) {
        const std::int64_t source = incoming_neighbors[edge];
        const std::int64_t degree =
            outgoing_offsets[source + 1] - outgoing_offsets[source];
        if (degree > 0) incoming += rank[source] / degree;
    }
    const double base =
        (1.0 - alpha) / count + alpha * (*dangling) / count;
    next[vertex] = base + alpha * incoming;
}

__global__ void l1_difference(
    const double* left,
    const double* right,
    std::int64_t count,
    double* difference) {
    const std::int64_t vertex =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vertex < count) atomicAdd(difference, fabs(left[vertex] - right[vertex]));
}

__global__ void initialize_betweenness_source(
    std::int64_t count,
    std::int64_t source,
    std::int64_t* distance,
    double* sigma,
    double* dependency) {
    const std::int64_t vertex =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vertex >= count) return;
    distance[vertex] = vertex == source ? 0 : -1;
    sigma[vertex] = vertex == source ? 1.0 : 0.0;
    dependency[vertex] = 0.0;
}

__global__ void brandes_bfs_level(
    std::int64_t count,
    const std::int64_t* offsets,
    const std::int64_t* neighbors,
    int level,
    std::int64_t* distance,
    double* sigma,
    int* discovered,
    std::int64_t* reached) {
    const std::int64_t vertex =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vertex >= count || distance[vertex] != level) return;
    const double paths = sigma[vertex];
    for (std::int64_t edge = offsets[vertex]; edge < offsets[vertex + 1]; ++edge) {
        const std::int64_t neighbor = neighbors[edge];
        const auto previous = atomicCAS(
            reinterpret_cast<unsigned long long*>(&distance[neighbor]),
            static_cast<unsigned long long>(-1LL),
            static_cast<unsigned long long>(level + 1));
        if (previous == static_cast<unsigned long long>(-1LL)) {
            atomicExch(discovered, 1);
            atomicAdd(
                reinterpret_cast<unsigned long long*>(reached),
                static_cast<unsigned long long>(1));
        }
        if (distance[neighbor] == level + 1) {
            atomicAdd(&sigma[neighbor], paths);
        }
    }
}

__global__ void brandes_dependency_level(
    std::int64_t count,
    const std::int64_t* offsets,
    const std::int64_t* neighbors,
    int level,
    std::int64_t source,
    int endpoints,
    const std::int64_t* distance,
    const double* sigma,
    double* dependency,
    double* output) {
    const std::int64_t vertex =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vertex >= count || distance[vertex] != level) return;
    double value = 0.0;
    for (std::int64_t edge = offsets[vertex]; edge < offsets[vertex + 1]; ++edge) {
        const std::int64_t successor = neighbors[edge];
        if (distance[successor] == level + 1 && sigma[successor] != 0.0) {
            value += (sigma[vertex] / sigma[successor]) *
                     (1.0 + dependency[successor]);
        }
    }
    dependency[vertex] = value;
    if (vertex != source) output[vertex] += value + (endpoints ? 1.0 : 0.0);
}

__global__ void add_endpoint_source(
    double* output, std::int64_t source, std::int64_t reached) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && reached > 0) {
        output[source] += static_cast<double>(reached - 1);
    }
}

}  // namespace

extern "C" const char* yigraph_cuda_version() {
    return "yigraph-native-cuda/3 pagerank-brandes-split-transfer";
}

extern "C" int yigraph_cuda_pagerank_unweighted(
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
    std::size_t error_capacity) {
    try {
        if (vertex_count < 0 || offsets == nullptr || incoming_offsets == nullptr ||
            output == nullptr || max_iterations <= 0 || tolerance <= 0.0 ||
            alpha < 0.0 || alpha > 1.0) {
            throw std::invalid_argument("invalid CUDA PageRank parameters");
        }
        if (vertex_count == 0) {
            if (iterations != nullptr) *iterations = 0;
            if (converged != nullptr) *converged = 1;
            if (kernel_milliseconds != nullptr) *kernel_milliseconds = 0.0f;
            if (result_d2h_milliseconds != nullptr) *result_d2h_milliseconds = 0.0f;
            if (result_d2h_bytes != nullptr) *result_d2h_bytes = 0;
            return 0;
        }
        const std::int64_t edge_count = incoming_offsets[vertex_count];
        if (edge_count > 0 && incoming_neighbors == nullptr) {
            throw std::invalid_argument("incoming CSR neighbors are missing");
        }
        check_cuda(cudaSetDevice(device), "cudaSetDevice");

        DeviceBuffer<std::int64_t> device_offsets(vertex_count + 1);
        DeviceBuffer<std::int64_t> device_incoming_offsets(vertex_count + 1);
        DeviceBuffer<std::int64_t> device_incoming_neighbors(edge_count);
        DeviceBuffer<double> rank(vertex_count);
        DeviceBuffer<double> next(vertex_count);
        DeviceBuffer<double> dangling(1);
        DeviceBuffer<double> difference(1);
        cudaEvent_t h2d_start;
        cudaEvent_t h2d_stop;
        check_cuda(cudaEventCreate(&h2d_start), "cudaEventCreate(h2d_start)");
        check_cuda(cudaEventCreate(&h2d_stop), "cudaEventCreate(h2d_stop)");
        check_cuda(cudaEventRecord(h2d_start), "cudaEventRecord(h2d_start)");
        check_cuda(cudaMemcpy(
            device_offsets.get(), offsets,
            (vertex_count + 1) * sizeof(std::int64_t), cudaMemcpyHostToDevice),
            "copy outgoing offsets");
        check_cuda(cudaMemcpy(
            device_incoming_offsets.get(), incoming_offsets,
            (vertex_count + 1) * sizeof(std::int64_t), cudaMemcpyHostToDevice),
            "copy incoming offsets");
        if (edge_count > 0) {
            check_cuda(cudaMemcpy(
                device_incoming_neighbors.get(), incoming_neighbors,
                edge_count * sizeof(std::int64_t), cudaMemcpyHostToDevice),
                "copy incoming neighbors");
        }
        check_cuda(cudaEventRecord(h2d_stop), "cudaEventRecord(h2d_stop)");
        check_cuda(cudaEventSynchronize(h2d_stop), "cudaEventSynchronize(h2d_stop)");
        float h2d_milliseconds = 0.0f;
        check_cuda(cudaEventElapsedTime(
            &h2d_milliseconds, h2d_start, h2d_stop),
            "cudaEventElapsedTime(h2d)");

        cudaEvent_t start;
        cudaEvent_t stop;
        check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
        check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");
        check_cuda(cudaEventRecord(start), "cudaEventRecord(start)");
        constexpr int threads = 256;
        const int blocks = static_cast<int>((vertex_count + threads - 1) / threads);
        initialize_rank<<<blocks, threads>>>(
            rank.get(), vertex_count, 1.0 / vertex_count);
        check_cuda(cudaGetLastError(), "initialize_rank kernel");
        double* current_rank = rank.get();
        double* candidate_rank = next.get();

        bool did_converge = false;
        int completed = 0;
        double host_difference = 0.0;
        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            check_cuda(cudaMemset(dangling.get(), 0, sizeof(double)), "clear dangling");
            check_cuda(cudaMemset(difference.get(), 0, sizeof(double)), "clear difference");
            dangling_sum<<<blocks, threads>>>(
                device_offsets.get(), current_rank, vertex_count, dangling.get());
            pagerank_pull<<<blocks, threads>>>(
                device_offsets.get(), device_incoming_offsets.get(),
                device_incoming_neighbors.get(), current_rank, candidate_rank,
                dangling.get(), vertex_count, alpha);
            l1_difference<<<blocks, threads>>>(
                current_rank, candidate_rank, vertex_count, difference.get());
            check_cuda(cudaGetLastError(), "PageRank iteration kernels");
            check_cuda(cudaMemcpy(
                &host_difference, difference.get(), sizeof(double),
                cudaMemcpyDeviceToHost), "copy PageRank difference");
            std::swap(current_rank, candidate_rank);
            completed = iteration + 1;
            if (host_difference < vertex_count * tolerance) {
                did_converge = true;
                break;
            }
        }
        check_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
        float milliseconds = 0.0f;
        check_cuda(cudaEventElapsedTime(&milliseconds, start, stop),
                   "cudaEventElapsedTime");

        cudaEvent_t d2h_start;
        cudaEvent_t d2h_stop;
        check_cuda(cudaEventCreate(&d2h_start), "cudaEventCreate(d2h_start)");
        check_cuda(cudaEventCreate(&d2h_stop), "cudaEventCreate(d2h_stop)");
        check_cuda(cudaEventRecord(d2h_start), "cudaEventRecord(d2h_start)");
        check_cuda(cudaMemcpy(
            output, current_rank, vertex_count * sizeof(double),
            cudaMemcpyDeviceToHost), "copy PageRank output");
        check_cuda(cudaEventRecord(d2h_stop), "cudaEventRecord(d2h_stop)");
        check_cuda(cudaEventSynchronize(d2h_stop), "cudaEventSynchronize(d2h_stop)");
        float d2h_milliseconds = 0.0f;
        check_cuda(cudaEventElapsedTime(
            &d2h_milliseconds, d2h_start, d2h_stop),
            "cudaEventElapsedTime(d2h)");
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaEventDestroy(d2h_start);
        cudaEventDestroy(d2h_stop);
        cudaEventDestroy(h2d_start);
        cudaEventDestroy(h2d_stop);

        if (iterations != nullptr) *iterations = completed;
        if (converged != nullptr) *converged = did_converge ? 1 : 0;
        if (graph_h2d_milliseconds != nullptr) {
            *graph_h2d_milliseconds = h2d_milliseconds;
        }
        if (graph_h2d_bytes != nullptr) {
            *graph_h2d_bytes = static_cast<std::uint64_t>(
                (2 * (vertex_count + 1) + edge_count) * sizeof(std::int64_t));
        }
        if (kernel_milliseconds != nullptr) *kernel_milliseconds = milliseconds;
        if (result_d2h_milliseconds != nullptr) {
            *result_d2h_milliseconds = d2h_milliseconds;
        }
        if (result_d2h_bytes != nullptr) {
            *result_d2h_bytes = static_cast<std::uint64_t>(vertex_count) * sizeof(double);
        }
        return 0;
    } catch (const std::exception& exception) {
        set_error(error, error_capacity, exception.what());
        return 1;
    } catch (...) {
        set_error(error, error_capacity, "unknown native CUDA failure");
        return 2;
    }
}

extern "C" int yigraph_cuda_betweenness_unweighted(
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
    std::size_t error_capacity) {
    try {
        if (vertex_count < 0 || offsets == nullptr || source_count < 0 ||
            (source_count > 0 && sources == nullptr) || output == nullptr) {
            throw std::invalid_argument("invalid CUDA betweenness parameters");
        }
        if (vertex_count == 0) {
            if (graph_h2d_milliseconds) *graph_h2d_milliseconds = 0.0f;
            if (graph_h2d_bytes) *graph_h2d_bytes = 0;
            if (kernel_milliseconds) *kernel_milliseconds = 0.0f;
            if (result_d2h_milliseconds) *result_d2h_milliseconds = 0.0f;
            if (result_d2h_bytes) *result_d2h_bytes = 0;
            return 0;
        }
        const std::int64_t edge_count = offsets[vertex_count];
        if (edge_count > 0 && neighbors == nullptr) {
            throw std::invalid_argument("CSR neighbors are missing");
        }
        check_cuda(cudaSetDevice(device), "cudaSetDevice");

        DeviceBuffer<std::int64_t> device_offsets(vertex_count + 1);
        DeviceBuffer<std::int64_t> device_neighbors(edge_count);
        DeviceBuffer<std::int64_t> device_sources(source_count);
        DeviceBuffer<std::int64_t> distance(vertex_count);
        DeviceBuffer<double> sigma(vertex_count);
        DeviceBuffer<double> dependency(vertex_count);
        DeviceBuffer<double> scores(vertex_count);
        DeviceBuffer<int> discovered(1);
        DeviceBuffer<std::int64_t> reached(1);

        cudaEvent_t h2d_start;
        cudaEvent_t h2d_stop;
        check_cuda(cudaEventCreate(&h2d_start), "cudaEventCreate(bc_h2d_start)");
        check_cuda(cudaEventCreate(&h2d_stop), "cudaEventCreate(bc_h2d_stop)");
        check_cuda(cudaEventRecord(h2d_start), "cudaEventRecord(bc_h2d_start)");
        check_cuda(cudaMemcpy(
            device_offsets.get(), offsets,
            (vertex_count + 1) * sizeof(std::int64_t), cudaMemcpyHostToDevice),
            "copy betweenness offsets");
        if (edge_count > 0) {
            check_cuda(cudaMemcpy(
                device_neighbors.get(), neighbors,
                edge_count * sizeof(std::int64_t), cudaMemcpyHostToDevice),
                "copy betweenness neighbors");
        }
        if (source_count > 0) {
            check_cuda(cudaMemcpy(
                device_sources.get(), sources,
                source_count * sizeof(std::int64_t), cudaMemcpyHostToDevice),
                "copy betweenness sources");
        }
        check_cuda(cudaEventRecord(h2d_stop), "cudaEventRecord(bc_h2d_stop)");
        check_cuda(cudaEventSynchronize(h2d_stop), "cudaEventSynchronize(bc_h2d_stop)");
        float h2d_milliseconds = 0.0f;
        check_cuda(cudaEventElapsedTime(
            &h2d_milliseconds, h2d_start, h2d_stop),
            "cudaEventElapsedTime(bc_h2d)");

        constexpr int threads = 256;
        const int blocks = static_cast<int>((vertex_count + threads - 1) / threads);
        check_cuda(cudaMemset(scores.get(), 0, vertex_count * sizeof(double)),
                   "clear betweenness output");
        cudaEvent_t kernel_start;
        cudaEvent_t kernel_stop;
        check_cuda(cudaEventCreate(&kernel_start), "cudaEventCreate(bc_kernel_start)");
        check_cuda(cudaEventCreate(&kernel_stop), "cudaEventCreate(bc_kernel_stop)");
        check_cuda(cudaEventRecord(kernel_start), "cudaEventRecord(bc_kernel_start)");
        for (std::int64_t source_index = 0; source_index < source_count;
             ++source_index) {
            const std::int64_t source = sources[source_index];
            if (source < 0 || source >= vertex_count) continue;
            initialize_betweenness_source<<<blocks, threads>>>(
                vertex_count, source, distance.get(), sigma.get(), dependency.get());
            check_cuda(cudaMemset(reached.get(), 0, sizeof(std::int64_t)),
                       "clear reached count");
            const std::int64_t one = 1;
            check_cuda(cudaMemcpy(
                reached.get(), &one, sizeof(one), cudaMemcpyHostToDevice),
                "initialize reached count");
            int level = 0;
            int host_discovered = 1;
            while (host_discovered != 0) {
                check_cuda(cudaMemset(discovered.get(), 0, sizeof(int)),
                           "clear discovered flag");
                brandes_bfs_level<<<blocks, threads>>>(
                    vertex_count, device_offsets.get(), device_neighbors.get(),
                    level, distance.get(), sigma.get(), discovered.get(), reached.get());
                check_cuda(cudaGetLastError(), "Brandes BFS kernel");
                check_cuda(cudaMemcpy(
                    &host_discovered, discovered.get(), sizeof(int),
                    cudaMemcpyDeviceToHost), "copy discovered flag");
                if (host_discovered != 0) ++level;
            }
            for (int dependency_level = level; dependency_level >= 0;
                 --dependency_level) {
                brandes_dependency_level<<<blocks, threads>>>(
                    vertex_count, device_offsets.get(), device_neighbors.get(),
                    dependency_level, source, endpoints, distance.get(), sigma.get(),
                    dependency.get(), scores.get());
            }
            if (endpoints) {
                std::int64_t host_reached = 0;
                check_cuda(cudaMemcpy(
                    &host_reached, reached.get(), sizeof(host_reached),
                    cudaMemcpyDeviceToHost), "copy reached count");
                add_endpoint_source<<<1, 1>>>(scores.get(), source, host_reached);
            }
            check_cuda(cudaGetLastError(), "Brandes dependency kernel");
        }
        check_cuda(cudaEventRecord(kernel_stop), "cudaEventRecord(bc_kernel_stop)");
        check_cuda(cudaEventSynchronize(kernel_stop), "cudaEventSynchronize(bc_kernel_stop)");
        float kernel_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(
            &kernel_ms, kernel_start, kernel_stop),
            "cudaEventElapsedTime(bc_kernel)");

        cudaEvent_t d2h_start;
        cudaEvent_t d2h_stop;
        check_cuda(cudaEventCreate(&d2h_start), "cudaEventCreate(bc_d2h_start)");
        check_cuda(cudaEventCreate(&d2h_stop), "cudaEventCreate(bc_d2h_stop)");
        check_cuda(cudaEventRecord(d2h_start), "cudaEventRecord(bc_d2h_start)");
        check_cuda(cudaMemcpy(
            output, scores.get(), vertex_count * sizeof(double),
            cudaMemcpyDeviceToHost), "copy betweenness output");
        check_cuda(cudaEventRecord(d2h_stop), "cudaEventRecord(bc_d2h_stop)");
        check_cuda(cudaEventSynchronize(d2h_stop), "cudaEventSynchronize(bc_d2h_stop)");
        float d2h_milliseconds = 0.0f;
        check_cuda(cudaEventElapsedTime(
            &d2h_milliseconds, d2h_start, d2h_stop),
            "cudaEventElapsedTime(bc_d2h)");

        cudaEventDestroy(h2d_start);
        cudaEventDestroy(h2d_stop);
        cudaEventDestroy(kernel_start);
        cudaEventDestroy(kernel_stop);
        cudaEventDestroy(d2h_start);
        cudaEventDestroy(d2h_stop);
        if (graph_h2d_milliseconds) *graph_h2d_milliseconds = h2d_milliseconds;
        if (graph_h2d_bytes) {
            *graph_h2d_bytes = static_cast<std::uint64_t>(
                (vertex_count + 1 + edge_count + source_count) *
                sizeof(std::int64_t));
        }
        if (kernel_milliseconds) *kernel_milliseconds = kernel_ms;
        if (result_d2h_milliseconds) *result_d2h_milliseconds = d2h_milliseconds;
        if (result_d2h_bytes) {
            *result_d2h_bytes = static_cast<std::uint64_t>(vertex_count) *
                                sizeof(double);
        }
        return 0;
    } catch (const std::exception& exception) {
        set_error(error, error_capacity, exception.what());
        return 1;
    } catch (...) {
        set_error(error, error_capacity, "unknown native CUDA betweenness failure");
        return 2;
    }
}
