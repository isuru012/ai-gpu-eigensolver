#include <cstdio>
#include <cuda_runtime.h>

__global__ void write_value(int* value) {
    *value = 42;
}

#define CHECK_CUDA(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        return 1; \
    } \
} while (0)

int main() {
    int runtime = 0;
    int driver = 0;
    cudaDeviceProp device{};
    CHECK_CUDA(cudaRuntimeGetVersion(&runtime));
    CHECK_CUDA(cudaDriverGetVersion(&driver));
    CHECK_CUDA(cudaGetDeviceProperties(&device, 0));

    int* buffer = nullptr;
    CHECK_CUDA(cudaMalloc(&buffer, sizeof(int)));
    write_value<<<1, 1>>>(buffer);
    CHECK_CUDA(cudaGetLastError());

    int value = 0;
    CHECK_CUDA(cudaMemcpy(&value, buffer, sizeof(value), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(buffer));
    std::printf("MSVC=%d runtime=%d driver_api=%d device=%s sm_%d%d value=%d\n",
                _MSC_VER, runtime, driver, device.name, device.major, device.minor, value);
    return value != 42;
}
