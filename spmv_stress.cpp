#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>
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

// rocSPARSE Error Checker
#define ROCSPARSE_CHECK(command) { \
    rocsparse_status status = command; \
    if (status != rocsparse_status_success) { \
        std::cerr << "rocSPARSE Error at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

int main() {
    // 1. Setup Matrix Dimensions (10 Million rows)
    rocsparse_int M = 10000000;
    rocsparse_int N = 10000000;
    
    // A tridiagonal matrix has 3 non-zeros per row (except the first and last row)
    rocsparse_int NNZ = 3 * M - 2; 

    float alpha = 1.0f;
    float beta = 0.0f;

    std::cout << "Initializing rocSPARSE SpMV Stress Test..." << std::endl;
    std::cout << "Matrix: " << M << "x" << N << " with " << NNZ << " non-zeros." << std::endl;

    // 2. Allocate Host Memory for CSR format
    std::vector<rocsparse_int> h_row_ptr(M + 1);
    std::vector<rocsparse_int> h_col_ind(NNZ);
    std::vector<float> h_val(NNZ);
    std::vector<float> h_x(N, 1.0f);
    std::vector<float> h_y(M, 0.0f);

    // Generate a 1D Poisson (Tridiagonal) Matrix
    std::cout << "Generating CSR Matrix data on CPU..." << std::endl;
    h_row_ptr[0] = 0;
    int nnz_cnt = 0;
    for (int i = 0; i < M; i++) {
        if (i > 0) { // Left neighbor
            h_col_ind[nnz_cnt] = i - 1;
            h_val[nnz_cnt] = -1.0f;
            nnz_cnt++;
        }
        // Main diagonal
        h_col_ind[nnz_cnt] = i;
        h_val[nnz_cnt] = 2.0f;
        nnz_cnt++;
        
        if (i < M - 1) { // Right neighbor
            h_col_ind[nnz_cnt] = i + 1;
            h_val[nnz_cnt] = -1.0f;
            nnz_cnt++;
        }
        h_row_ptr[i+1] = nnz_cnt;
    }

    // 3. Allocate Device Memory
    rocsparse_int *d_row_ptr, *d_col_ind;
    float *d_val, *d_x, *d_y;
    
    HIP_CHECK(hipMalloc(&d_row_ptr, (M + 1) * sizeof(rocsparse_int)));
    HIP_CHECK(hipMalloc(&d_col_ind, NNZ * sizeof(rocsparse_int)));
    HIP_CHECK(hipMalloc(&d_val, NNZ * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, M * sizeof(float)));

    // Copy data to GPU
    HIP_CHECK(hipMemcpy(d_row_ptr, h_row_ptr.data(), (M + 1) * sizeof(rocsparse_int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_col_ind, h_col_ind.data(), NNZ * sizeof(rocsparse_int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_val, h_val.data(), NNZ * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y, h_y.data(), M * sizeof(float), hipMemcpyHostToDevice));

    // 4. Initialize rocSPARSE
    rocsparse_handle handle;
    ROCSPARSE_CHECK(rocsparse_create_handle(&handle));

    rocsparse_mat_descr descr;
    ROCSPARSE_CHECK(rocsparse_create_mat_descr(&descr));

    // 5. Warm-up run
    std::cout << "Warming up the GPU..." << std::endl;
    ROCSPARSE_CHECK(rocsparse_scsrmv(handle, rocsparse_operation_none, M, N, NNZ, 
                                     &alpha, descr, d_val, d_row_ptr, d_col_ind, 
                                     d_x, &beta, d_y));
    HIP_CHECK(hipDeviceSynchronize());

    // Setup high-precision timers
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    // 6. The Benchmark Loop
    int iterations = 100;
    std::cout << "Running SpMV benchmark for " << iterations << " iterations..." << std::endl;
    
    HIP_CHECK(hipEventRecord(start));
    
    for(int i = 0; i < iterations; i++) {
        ROCSPARSE_CHECK(rocsparse_scsrmv(handle, rocsparse_operation_none, M, N, NNZ, 
                                         &alpha, descr, d_val, d_row_ptr, d_col_ind, 
                                         d_x, &beta, d_y));
    }
    
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));

    // 7. Calculate Performance
    float milliseconds = 0;
    HIP_CHECK(hipEventElapsedTime(&milliseconds, start, stop));
    float avg_ms = milliseconds / iterations;
    
    // Memory Bandwidth Calculation for SpMV (Bytes accessed)
    // Row ptrs + Col indices + Values + X vector + Y vector
    double bytes_accessed = (double)(M + 1) * sizeof(rocsparse_int) + 
                            (double)NNZ * sizeof(rocsparse_int) + 
                            (double)NNZ * sizeof(float) + 
                            (double)N * sizeof(float) + 
                            (double)M * sizeof(float);
                            
    double bandwidthGBs = (bytes_accessed / (avg_ms / 1000.0)) / 1e9;

    std::cout << "Average Kernel Execution Time: " << avg_ms << " ms" << std::endl;
    std::cout << "Effective Sparse Memory Bandwidth: " << bandwidthGBs << " GB/s" << std::endl;

    // Cleanup
    HIP_CHECK(hipFree(d_row_ptr));
    HIP_CHECK(hipFree(d_col_ind));
    HIP_CHECK(hipFree(d_val));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
    ROCSPARSE_CHECK(rocsparse_destroy_mat_descr(descr));
    ROCSPARSE_CHECK(rocsparse_destroy_handle(handle));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    return 0;
}

/**
    # Load your foundation and the rocSPARSE module
    module load ROCm-LLVM/19.0.0-GCCcore-14.2.0-ROCm-6.4.1
    module load HIP/6.4.1-rocm-compilers-19.0.0-ROCm-6.4.1
    module load rocSPARSE/3.4.0-rocm-compilers-19.0.0-ROCm-6.4.1

    # Compile and link the rocSPARSE library
    amdclang++ -O3 -x hip --offload-arch=gfx90a spmv_stress.cpp -o spmv_stress -lrocsparse
*/