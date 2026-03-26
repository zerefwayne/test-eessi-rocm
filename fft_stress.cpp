#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>
#include <iostream>
#include <vector>
#include <cmath>

// HIP Error Checker
#define HIP_CHECK(command) { \
    hipError_t status = command; \
    if (status != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(status) \
                  << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

// hipFFT Error Checker
#define HIPFFT_CHECK(command) { \
    hipfftResult status = command; \
    if (status != HIPFFT_SUCCESS) { \
        std::cerr << "hipFFT Error code: " << status \
                  << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

int main() {
    // 1. Setup a massive 3D Grid (256 x 256 x 256)
    int NX = 256;
    int NY = 256;
    int NZ = 256;
    
    long long N = (long long)NX * NY * NZ;
    size_t bytes = N * sizeof(hipfftComplex);

    std::cout << "Initializing hipFFT 3D C2C Stress Test..." << std::endl;
    std::cout << "Grid Dimensions: " << NX << " x " << NY << " x " << NZ << std::endl;
    std::cout << "Total Elements: " << N << " (" << bytes / (1024.0 * 1024.0) << " MB per array)" << std::endl;

    // 2. Allocate Host Memory
    std::vector<hipfftComplex> h_idata(N);
    
    // Fill the grid with some dummy complex numbers
    std::cout << "Generating 3D spatial data on CPU..." << std::endl;
    for (long long i = 0; i < N; i++) {
        h_idata[i].x = sin(i * 0.001f); // Real part
        h_idata[i].y = cos(i * 0.001f); // Imaginary part
    }

    // 3. Allocate Device Memory
    hipfftComplex *d_idata, *d_odata;
    HIP_CHECK(hipMalloc(&d_idata, bytes));
    HIP_CHECK(hipMalloc(&d_odata, bytes));

    // Copy data to GPU
    HIP_CHECK(hipMemcpy(d_idata, h_idata.data(), bytes, hipMemcpyHostToDevice));

    // 4. Create the FFT Plan
    // The "Plan" is where rocFFT pre-compiles the exact sequence of memory 
    // transposes needed for this specific grid size.
    std::cout << "Compiling the 3D FFT Plan (This may take a second)..." << std::endl;
    hipfftHandle plan;
    HIPFFT_CHECK(hipfftPlan3d(&plan, NX, NY, NZ, HIPFFT_C2C));

    // 5. Warm-up run
    std::cout << "Warming up the GPU..." << std::endl;
    HIPFFT_CHECK(hipfftExecC2C(plan, d_idata, d_odata, HIPFFT_FORWARD));
    HIP_CHECK(hipDeviceSynchronize());

    // Setup high-precision timers
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    // 6. The Benchmark Loop
    int iterations = 50;
    std::cout << "Running 3D FFT benchmark for " << iterations << " iterations..." << std::endl;
    
    HIP_CHECK(hipEventRecord(start));
    
    for(int i = 0; i < iterations; i++) {
        // Run the Forward Transform (Spatial to Frequency domain)
        HIPFFT_CHECK(hipfftExecC2C(plan, d_idata, d_odata, HIPFFT_FORWARD));
    }
    
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));

    // 7. Calculate Performance
    float milliseconds = 0;
    HIP_CHECK(hipEventElapsedTime(&milliseconds, start, stop));
    float avg_ms = milliseconds / iterations;
    
    // Formula for 3D C2C FFT floating point operations
    double total_flops = 5.0 * (double)N * log2((double)N);
    double gflops = (total_flops / (avg_ms / 1000.0)) / 1e9;

    std::cout << "Average Kernel Execution Time: " << avg_ms << " ms" << std::endl;
    std::cout << "Effective Performance: " << gflops << " GFLOPS" << std::endl;

    // Cleanup
    HIPFFT_CHECK(hipfftDestroy(plan));
    HIP_CHECK(hipFree(d_idata));
    HIP_CHECK(hipFree(d_odata));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    return 0;
}

/**
    # Load your foundation and the FFT modules
    module load ROCm-LLVM/19.0.0-GCCcore-14.2.0-ROCm-6.4.1
    module load HIP/6.4.1-rocm-compilers-19.0.0-ROCm-6.4.1
    module load rocFFT/1.0.32-rocm-compilers-19.0.0-ROCm-6.4.1-nompi
    module load hipFFT/1.0.18-rocm-compilers-19.0.0-ROCm-6.4.1-nompi

    # Compile and link the hipFFT library
    amdclang++ -O3 -x hip --offload-arch=gfx90a fft_stress.cpp -o fft_stress -lhipfft
*/
