/**
 * @file kernel_timing.cpp
 * @brief Times the alpha (row) and beta (column) update kernels separately.
 */

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

namespace fastsinkhorn {
void launchUpdateAlpha(const float*, const float*, const float*, float*, int, int, float);
void launchUpdateBeta(const float*, const float*, const float*, float*, float*, int, int, float);
size_t betaWorkspaceSize(int n, int m);
}
using namespace fastsinkhorn;

int main() {
    const int reps = 200;
    for (int N : {1024, 2048, 4096, 8192}) {
        std::vector<float> C(static_cast<size_t>(N) * N);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                float d = float(i - j) / (N - 1);
                C[static_cast<size_t>(i) * N + j] = d * d;
            }
        std::vector<float> logw(N, -logf(float(N)));
        float *d_C, *d_logw, *d_a, *d_b, *d_work;
        cudaMalloc(&d_C, C.size() * sizeof(float));
        cudaMalloc(&d_logw, N * sizeof(float));
        cudaMalloc(&d_a, N * sizeof(float));
        cudaMalloc(&d_b, N * sizeof(float));
        cudaMalloc(&d_work, betaWorkspaceSize(N, N) * sizeof(float));
        cudaMemcpy(d_C, C.data(), C.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_logw, logw.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_a, 0, N * sizeof(float));
        cudaMemset(d_b, 0, N * sizeof(float));

        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float ms_alpha = 0, ms_beta = 0;
        for (int which = 0; which < 2; ++which) {
            for (int r = 0; r < 10; ++r) launchUpdateAlpha(d_C, d_logw, d_b, d_a, N, N, 0.01f);
            cudaEventRecord(t0);
            for (int r = 0; r < reps; ++r) {
                if (which == 0) launchUpdateAlpha(d_C, d_logw, d_b, d_a, N, N, 0.01f);
                else            launchUpdateBeta(d_C, d_logw, d_a, d_b, d_work, N, N, 0.01f);
            }
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            cudaEventElapsedTime(which == 0 ? &ms_alpha : &ms_beta, t0, t1);
        }
        printf("N=%5d  alpha %.3f ms/iter  beta %.3f ms/iter  (beta/alpha = %.2fx)\n",
               N, ms_alpha / reps, ms_beta / reps, ms_beta / ms_alpha);
        cudaFree(d_C); cudaFree(d_logw); cudaFree(d_a); cudaFree(d_b); cudaFree(d_work);
        cudaEventDestroy(t0); cudaEventDestroy(t1);
    }
    return 0;
}
