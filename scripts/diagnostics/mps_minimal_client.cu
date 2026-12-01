#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void event(const char* stage, cudaError_t code, double duration_ms,
           const std::string& detail = "") {
    std::printf(
        "{\"pid\":%d,\"stage\":\"%s\",\"cuda_code\":%d,"
        "\"cuda_name\":\"%s\",\"duration_ms\":%.6f,\"detail\":\"%s\"}\n",
        static_cast<int>(getpid()), stage, static_cast<int>(code),
        cudaGetErrorName(code), duration_ms, detail.c_str());
    std::fflush(stdout);
}

template <typename Function>
bool cuda_step(const char* stage, Function&& function) {
    const auto start = Clock::now();
    const cudaError_t code = function();
    event(stage, code, elapsed_ms(start), code == cudaSuccess ? "" : cudaGetErrorString(code));
    return code == cudaSuccess;
}

bool exists(const std::string& path) { return access(path.c_str(), F_OK) == 0; }

bool wait_for(const std::string& path, int timeout_s) {
    const auto deadline = Clock::now() + std::chrono::seconds(timeout_s);
    while (!exists(path) && Clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return exists(path);
}

bool touch(const std::string& path) {
    FILE* handle = std::fopen(path.c_str(), "w");
    if (!handle) return false;
    std::fprintf(handle, "%d\n", static_cast<int>(getpid()));
    return std::fclose(handle) == 0;
}

__global__ void fill_kernel(int* output, int count, int salt) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = index ^ salt;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s CLIENT_ID READY_FILE START_GATE RELEASE_GATE\n", argv[0]);
        return 64;
    }
    const int client_id = std::atoi(argv[1]);
    const std::string ready_file = argv[2];
    const std::string start_gate = argv[3];
    const std::string release_gate = argv[4];
    std::printf(
        "{\"pid\":%d,\"client_id\":%d,\"stage\":\"process_start\","
        "\"active_thread_percentage\":\"%s\",\"per_context\":\"%s\"}\n",
        static_cast<int>(getpid()), client_id,
        std::getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") ?: "",
        std::getenv("CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING") ?: "");
    std::fflush(stdout);

    int device_count = 0;
    if (!cuda_step("cudaGetDeviceCount", [&] { return cudaGetDeviceCount(&device_count); })) return 10;
    if (device_count < 1) {
        event("device_count_check", cudaErrorNoDevice, 0.0, "device_count=0");
        return 11;
    }
    if (!cuda_step("cudaSetDevice", [] { return cudaSetDevice(0); })) return 12;

    cudaDeviceProp properties{};
    const auto prop_start = Clock::now();
    const cudaError_t prop_code = cudaGetDeviceProperties(&properties, 0);
    event("cudaGetDeviceProperties", prop_code, elapsed_ms(prop_start),
          prop_code == cudaSuccess ?
              ("visible_sm_count=" + std::to_string(properties.multiProcessorCount) +
               ";name=" + properties.name) : cudaGetErrorString(prop_code));
    if (prop_code != cudaSuccess) return 13;
    if (!cuda_step("cudaFree_context_init", [] { return cudaFree(nullptr); })) return 14;

    constexpr int count = 1 << 20;
    constexpr int salt = 0x5a5a;
    int* device_data = nullptr;
    if (!cuda_step("cudaMalloc", [&] { return cudaMalloc(&device_data, count * sizeof(int)); })) return 15;
    if (!cuda_step("cudaMemset", [&] { return cudaMemset(device_data, 0, count * sizeof(int)); })) return 16;

    if (!touch(ready_file)) {
        event("ready_file", cudaErrorUnknown, 0.0, std::strerror(errno));
        cudaFree(device_data);
        return 17;
    }
    event("ready", cudaSuccess, 0.0,
          "visible_sm_count=" + std::to_string(properties.multiProcessorCount));
    if (!wait_for(start_gate, 120)) {
        event("start_gate_timeout", cudaErrorUnknown, 120000.0, start_gate);
        cudaFree(device_data);
        return 18;
    }

    cudaEvent_t kernel_start = nullptr;
    cudaEvent_t kernel_end = nullptr;
    if (!cuda_step("cudaEventCreate_start", [&] { return cudaEventCreate(&kernel_start); })) return 19;
    if (!cuda_step("cudaEventCreate_end", [&] { return cudaEventCreate(&kernel_end); })) return 20;
    if (!cuda_step("cudaEventRecord_start", [&] { return cudaEventRecord(kernel_start); })) return 21;
    const auto launch_start = Clock::now();
    fill_kernel<<<(count + 255) / 256, 256>>>(device_data, count, salt);
    cudaError_t code = cudaGetLastError();
    event("kernel_launch", code, elapsed_ms(launch_start),
          code == cudaSuccess ? "" : cudaGetErrorString(code));
    if (code != cudaSuccess) return 22;
    if (!cuda_step("cudaEventRecord_end", [&] { return cudaEventRecord(kernel_end); })) return 23;
    if (!cuda_step("cudaDeviceSynchronize", [] { return cudaDeviceSynchronize(); })) return 24;
    float kernel_ms = 0.0f;
    const auto kernel_elapsed_start = Clock::now();
    code = cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_end);
    event("cudaEventElapsedTime", code, elapsed_ms(kernel_elapsed_start),
          code == cudaSuccess ? ("kernel_ms=" + std::to_string(kernel_ms)) : cudaGetErrorString(code));
    if (code != cudaSuccess) return 25;

    std::vector<int> host_data(count);
    if (!cuda_step("cudaMemcpy_D2H", [&] {
            return cudaMemcpy(host_data.data(), device_data, count * sizeof(int), cudaMemcpyDeviceToHost);
        })) return 26;
    const auto verify_start = Clock::now();
    int mismatches = 0;
    for (int index = 0; index < count; ++index) {
        if (host_data[index] != (index ^ salt)) ++mismatches;
    }
    event("verify", mismatches == 0 ? cudaSuccess : cudaErrorUnknown,
          elapsed_ms(verify_start), "mismatches=" + std::to_string(mismatches));
    touch(ready_file + ".completed");
    if (!wait_for(release_gate, 120)) {
        event("release_gate_timeout", cudaErrorUnknown, 120000.0, release_gate);
    }
    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_end);
    cudaFree(device_data);
    cudaDeviceReset();
    event("complete", mismatches == 0 ? cudaSuccess : cudaErrorUnknown, 0.0,
          "visible_sm_count=" + std::to_string(properties.multiProcessorCount));
    return mismatches == 0 ? 0 : 27;
}
