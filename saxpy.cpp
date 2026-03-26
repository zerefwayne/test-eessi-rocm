#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>

// A handy macro to catch HIP API errors
#define HIP_CHECK(command) { \
    hipError_t status = command; \
    if (status != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(status) \
                  << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

// ---------------------------------------------------------
// THE KERNEL: This runs entirely on the AMD GPU
// ---------------------------------------------------------
__global__ void saxpy_kernel(int n, float a, float *x, float *y) {
    // Calculate the global thread ID
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Ensure we don't read out of bounds
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    // 1. Setup the stress test (100 Million Elements = ~400MB per array)
    int N = 100000000;
    float a = 2.0f;
    size_t bytes = N * sizeof(float);

    std::cout << "Initializing SAXPY Benchmark..." << std::endl;
    std::cout << "Vector size: " << N << " elements (" << bytes / (1024.0 * 1024.0) << " MB per vector)" << std::endl;

    // Allocate Host (CPU) Memory
    std::vector<float> h_x(N, 1.0f);
    std::vector<float> h_y(N, 2.0f);

    // Allocate Device (GPU) Memory
    float *d_x, *d_y;
    HIP_CHECK(hipMalloc(&d_x, bytes));
    HIP_CHECK(hipMalloc(&d_y, bytes));

    // 2. Transfer Data from CPU to GPU (H2D)
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y, h_y.data(), bytes, hipMemcpyHostToDevice));

    // Setup Grid and Block dimensions
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    // Create high-precision HIP events for timing the kernel
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    // 3. Execute the Kernel (and time it!)
    HIP_CHECK(hipEventRecord(start));
    
    // Launch the kernel on the GPU
    hipLaunchKernelGGL(saxpy_kernel, dim3(blocksPerGrid), dim3(threadsPerBlock), 0, 0, N, a, d_x, d_y);
    
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop)); // Wait for the GPU to finish

    // 4. Transfer Data back from GPU to CPU (D2H)
    HIP_CHECK(hipMemcpy(h_y.data(), d_y, bytes, hipMemcpyDeviceToHost));

    // 5. Verify the results
    float maxError = 0.0f;
    for (int i = 0; i < N; i++) {
        maxError = std::max(maxError, std::abs(h_y[i] - 4.0f));
    }
    std::cout << "Max error: " << maxError << std::endl;

    // 6. Calculate Memory Bandwidth
    float milliseconds = 0;
    HIP_CHECK(hipEventElapsedTime(&milliseconds, start, stop));
    
    // SAXPY reads X, reads Y, and writes Y. 
    // Total bytes = 3 * N * sizeof(float)
    double totalBytes = 3.0 * (double)N * sizeof(float);
    double bandwidthGBs = (totalBytes / (milliseconds / 1000.0)) / 1e9;

    std::cout << "Kernel execution time: " << milliseconds << " ms" << std::endl;
    std::cout << "Effective Memory Bandwidth: " << bandwidthGBs << " GB/s" << std::endl;

    // Cleanup
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    return 0;
}

/**
    module load ROCm-LLVM/19.0.0-GCCcore-14.2.0-ROCm-6.4.1
    module load HIP/6.4.1-rocm-compilers-19.0.0-ROCm-6.4.1
    amdclang++ -O3 -x hip --offload-arch=gfx90a saxpy.cpp -o saxpy
*/