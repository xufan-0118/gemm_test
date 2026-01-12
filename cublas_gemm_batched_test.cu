#include <iostream>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <vector>
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}
#define CHECK_CUBLAS(call) { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "CUBLAS error: " << status << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}
// initialize column-major matrix with small integers for deterministic output
void initializeMatrix_colmajor(float* mat, int rows, int cols) {
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) {
            mat[c * rows + r] = static_cast<float>((r + 1) + (c + 1)); // deterministic values
        }
    }
}
// multiply column-major matrices: C(m x n) = A(m x k) * B(k x n)
void cpu_gemm_colmajor(const float* A, const float* B, float* C, int m, int n, int k) {
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < m; ++r) {
            float sum = 0.0f;
            for (int t = 0; t < k; ++t) {
                sum += A[t * m + r] * B[c * k + t];
            }
            C[c * m + r] = sum;
        }
    }
}
void printMatrix_colmajor(const float* mat, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            std::cout << mat[c * rows + r] << " ";
        }
        std::cout << std::endl;
    }
}
int main() {
    const int batchCount = 2; // Number of matrices to multiply
    const int m = 16;          // Rows in A and C
    const int n = 16;          // Columns in B and C
    const int k = 16;          // Columns in A and rows in B
    // host buffers (column-major per matrix)
    std::vector<float> h_A(batchCount * m * k);
    std::vector<float> h_B(batchCount * k * n);
    std::vector<float> h_C(batchCount * m * n);
    std::vector<float> h_C_ref(batchCount * m * n);
    for (int i = 0; i < batchCount; ++i) {
        initializeMatrix_colmajor(h_A.data() + i * m * k, m, k);
        initializeMatrix_colmajor(h_B.data() + i * k * n, k, n);
        cpu_gemm_colmajor(h_A.data() + i * m * k, h_B.data() + i * k * n, h_C_ref.data() + i * m * n, m, n, k);
    }
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc((void**)&d_A, batchCount * m * k * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_B, batchCount * k * n * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_C, batchCount * m * n * sizeof(float)));
   // copy input matrices to device
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), d_A ? batchCount * m * k * sizeof(float) : 0, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), d_B ? batchCount * k * n * sizeof(float) : 0, cudaMemcpyHostToDevice));
     // build host arrays of device pointers (pointing into contiguous d_A/d_B/d_C)
    std::vector<float*> h_Aarray(batchCount);
    std::vector<float*> h_Barray(batchCount);
    std::vector<float*> h_Carray(batchCount);
    for (int i = 0; i < batchCount; ++i) {
        h_Aarray[i] = d_A + i * (m * k);
        h_Barray[i] = d_B + i * (k * n);
        h_Carray[i] = d_C + i * (m * n);
    }
    // allocate device arrays of pointers and copy pointer lists
    float **d_Aarray = nullptr, **d_Barray = nullptr, **d_Carray = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_Aarray, batchCount * sizeof(float*)));
    CHECK_CUDA(cudaMalloc((void**)&d_Barray, batchCount * sizeof(float*)));
    CHECK_CUDA(cudaMalloc((void**)&d_Carray, batchCount * sizeof(float*)));
    CHECK_CUDA(cudaMemcpy(d_Aarray, h_Aarray.data(), batchCount * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Barray, h_Barray.data(), batchCount * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Carray, h_Carray.data(), batchCount * sizeof(float*), cudaMemcpyHostToDevice));
    // cuBLAS handle
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    // leading dimensions for column-major storage
    int lda = m; // A is m x k
    int ldb = k; // B is k x n
    int ldc = m; // C is m x n
    // call cublasGemmBatchedEx with device pointer arrays
    CHECK_CUBLAS(
        cublasGemmBatchedEx(handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            m, n, k,
            &alpha,
            (const void* const*)d_Aarray, CUDA_R_32F, lda,
            (const void* const*)d_Barray, CUDA_R_32F, ldb,
            &beta,
            (void* const*)d_Carray, CUDA_R_32F, ldc,
            batchCount,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        )
    );
    // copy results back
    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, batchCount * m * n * sizeof(float), cudaMemcpyDeviceToHost));
    // verify and print
    const float eps = 1e-3f;
    bool ok = true;
    for (int b = 0; b < batchCount; ++b) {
        std::cout << "Batch " << b << " CPU reference (column-major layout displayed as rows):\n";
        printMatrix_colmajor(h_C_ref.data() + b * m * n, m, n);
        std::cout << "Batch " << b << " cuBLAS result:\n";
        printMatrix_colmajor(h_C.data() + b * m * n, m, n);
        // compare
        for (int i = 0; i < m * n; ++i) {
            float a = h_C_ref[b * m * n + i];
            float c = h_C[b * m * n + i];
            if (std::fabs(a - c) > eps) {
                std::cerr << "Mismatch batch " << b << " idx " << i << " cpu=" << a << " gpu=" << c << std::endl;
                ok = false;
            }
        }
        std::cout << std::endl;
    }
    std::cout << (ok ? "PASS: results match\n" : "FAIL: results differ\n");
    // cleanup
    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(d_Aarray));
    CHECK_CUDA(cudaFree(d_Barray));
    CHECK_CUDA(cudaFree(d_Carray));
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    return ok ? 0 : 1;
}