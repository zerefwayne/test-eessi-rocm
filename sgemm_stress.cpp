#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <iostream>
#include <vector>

// HIP Error Checker
#define HIP_CHECK(command) { \
    hipError_t status = command; \
    if (status != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(status) \
                  << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

// rocBLAS Error Checker
#define ROCBLAS_CHECK(command) { \
    rocblas_status status = command; \
    if (status != rocblas_status_success) { \
        std::cerr << "rocBLAS Error at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

int main() {
    // 1. Setup the Matrix Dimensions (8192 x 8192 is a standard HPC stress size)
    rocblas_int M = 8192;
    rocblas_int N = 8192;
    rocblas_int K = 8192;
    
    float alpha = 1.0f;
    float beta = 0.0f;

    size_t size_A = M * K * sizeof(float);
    size_t size_B = K * N * sizeof(float);
    size_t size_C = M * N * sizeof(float);

    std::cout << "Initializing rocBLAS SGEMM Stress Test..." << std::endl;
    std::cout << "Matrix Dimensions: M=" << M << ", N=" << N << ", K=" << K << std::endl;

    // Allocate Host Memory
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 1.0f);
    std::vector<float> h_C(M * N, 0.0f);

    // Allocate Device Memory
    float *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, size_A));
    HIP_CHECK(hipMalloc(&d_B, size_B));
    HIP_CHECK(hipMalloc(&d_C, size_C));

    // Copy data to GPU
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), size_A, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), size_B, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_C, h_C.data(), size_C, hipMemcpyHostToDevice));

    // 2. Initialize rocBLAS
    rocblas_handle handle;
    ROCBLAS_CHECK(rocblas_create_handle(&handle));

    // 3. Warm-up run (Never benchmark the first run due to library initialization overhead!)
    std::cout << "Warming up the GPU..." << std::endl;
    ROCBLAS_CHECK(rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                                M, N, K, &alpha, d_A, M, d_B, K, &beta, d_C, M));
    HIP_CHECK(hipDeviceSynchronize());

    // Setup high-precision timers
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    // 4. The Benchmark Loop
    int iterations = 10;
    std::cout << "Running benchmark for " << iterations << " iterations..." << std::endl;
    
    HIP_CHECK(hipEventRecord(start));
    
    for(int i = 0; i < iterations; i++) {
        ROCBLAS_CHECK(rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                                    M, N, K, &alpha, d_A, M, d_B, K, &beta, d_C, M));
    }
    
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));

    // 5. Calculate Performance (TFLOPS)
    float milliseconds = 0;
    HIP_CHECK(hipEventElapsedTime(&milliseconds, start, stop));
    
    float avg_ms = milliseconds / iterations;
    
    // Total FLOPs for GEMM = 2 * M * N * K
    double total_flops = 2.0 * (double)M * (double)N * (double)K;
    double tflops = (total_flops / (avg_ms / 1000.0)) / 1e12;

    std::cout << "Average Kernel Execution Time: " << avg_ms << " ms" << std::endl;
    std::cout << "Effective Performance: " << tflops << " TFLOPS" << std::endl;

    // Cleanup
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    ROCBLAS_CHECK(rocblas_destroy_handle(handle));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    return 0;
}

/**
    # Load your foundation and the rocBLAS math module
    module load ROCm-LLVM/19.0.0-GCCcore-14.2.0-ROCm-6.4.1
    module load HIP/6.4.1-rocm-compilers-19.0.0-ROCm-6.4.1
    module load rocBLAS/4.4.0-rocm-compilers-19.0.0-ROCm-6.4.1

    # Compile and link the rocBLAS library
    amdclang++ -O3 -x hip --offload-arch=gfx90a sgemm_stress.cpp -o sgemm_stress -lrocblas
*/