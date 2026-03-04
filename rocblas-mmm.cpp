#include <iostream>
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>

int main() {

    const int m = 2;
    const int n = 2;
    const int k = 2;

    float hA[m*k] = {1, 2,
                     3, 4};

    float hB[k*n] = {5, 6,
                     7, 8};

    float hC[m*n] = {0};

    float *dA, *dB, *dC;

    // Allocate GPU memory
    hipMalloc((void**)&dA, sizeof(float)*m*k);
    hipMalloc((void**)&dB, sizeof(float)*k*n);
    hipMalloc((void**)&dC, sizeof(float)*m*n);

    // Copy data to GPU
    hipMemcpy(dA, hA, sizeof(float)*m*k, hipMemcpyHostToDevice);
    hipMemcpy(dB, hB, sizeof(float)*k*n, hipMemcpyHostToDevice);

    rocblas_handle handle;
    rocblas_create_handle(&handle);

    float alpha = 1.0f;
    float beta = 0.0f;

    // C = alpha * A * B + beta * C
    rocblas_sgemm(handle,
                  rocblas_operation_none,
                  rocblas_operation_none,
                  m, n, k,
                  &alpha,
                  dA, m,
                  dB, k,
                  &beta,
                  dC, m);

    // Copy result back
    hipMemcpy(hC, dC, sizeof(float)*m*n, hipMemcpyDeviceToHost);

    std::cout << "Result matrix C:" << std::endl;
    for(int i=0;i<m;i++) {
        for(int j=0;j<n;j++)
            std::cout << hC[i*n + j] << " ";
        std::cout << std::endl;
    }

    // Cleanup
    rocblas_destroy_handle(handle);
    hipFree(dA);
    hipFree(dB);
    hipFree(dC);

    return 0;
}
