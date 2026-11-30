/**
 * @file ablation_beta_access.cu
 * @brief Memory-access ablation for the beta (column) update.
 *
 * The cost matrix is row-major, so a column reduction with one block per
 * column reads C with stride m: every thread of a warp touches a different
 * cache line. This experiment times that layout against column-coalesced
 * alternatives, where the threads of a warp own adjacent columns and walk
 * down the rows together, so each warp reads one contiguous 128-byte segment.
 *
 *   strided       one block per column, threads stride over rows (old kernel)
 *   stream        one thread per column, single pass over all rows
 *   tiled_H       one thread per (column, chunk of H rows), partial
 *                 (max, sum) pairs combined by a second small kernel
 *                 (the library kernel; H = kBetaRowChunk by default)
 *
 * All variants compute the same beta; the maximum deviation from the strided
 * kernel is reported.
 *
 * Output: experiments/data/ablation_beta_access.csv
 */

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace fastsinkhorn {
// Library kernel with an explicit rows-per-thread chunk.
void launchUpdateBetaChunked(const float*, const float*, const float*, float*, float*,
                             int, int, float, int);
size_t betaWorkspaceSize(int n, int m, int chunk);
}

// ----------------------------------------------------------------------------
// strided: the original design
// ----------------------------------------------------------------------------

__device__ __forceinline__ float warpMax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFF, v, o));
    return v;
}
__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFF, v, o);
    return v;
}
__device__ float blkMax(float v) {
    __shared__ float s[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    v = warpMax(v);
    if (lane == 0) s[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) / 32;
    v = (threadIdx.x < nw) ? s[threadIdx.x] : -FLT_MAX;
    if (wid == 0) v = warpMax(v);
    return v;
}
__device__ float blkSum(float v) {
    __shared__ float s[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    v = warpSum(v);
    if (lane == 0) s[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) / 32;
    v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.0f;
    if (wid == 0) v = warpSum(v);
    return v;
}

__global__ void betaStrided(const float* __restrict__ C, const float* __restrict__ log_mu,
                            const float* __restrict__ alpha, float* __restrict__ beta,
                            int n, int m, float eps) {
    const int j = blockIdx.x;
    const float inv_eps = 1.0f / eps;
    float tmax = -FLT_MAX;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        tmax = fmaxf(tmax, (alpha[i] - C[static_cast<size_t>(i) * m + j]) * inv_eps + log_mu[i]);
    float cmax = blkMax(tmax);
    __shared__ float sm;
    if (threadIdx.x == 0) sm = cmax;
    __syncthreads();
    cmax = sm;
    float tsum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        tsum += expf((alpha[i] - C[static_cast<size_t>(i) * m + j]) * inv_eps + log_mu[i] - cmax);
    float csum = blkSum(tsum);
    if (threadIdx.x == 0) beta[j] = -eps * (cmax + logf(fmaxf(csum, 1e-30f)));
}

// ----------------------------------------------------------------------------
// stream: one thread per column, online LogSumExp over all rows
// ----------------------------------------------------------------------------

__global__ void betaStream(const float* __restrict__ C, const float* __restrict__ log_mu,
                           const float* __restrict__ alpha, float* __restrict__ beta,
                           int n, int m, float eps) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    const float inv_eps = 1.0f / eps;
    float mx = -FLT_MAX, s = 0.0f;
    for (int i = 0; i < n; ++i) {
        float x = (alpha[i] - C[static_cast<size_t>(i) * m + j]) * inv_eps + log_mu[i];
        if (x > mx) { s = s * expf(mx - x) + 1.0f; mx = x; }
        else        { s += expf(x - mx); }
    }
    beta[j] = -eps * (mx + logf(fmaxf(s, 1e-30f)));
}

// ----------------------------------------------------------------------------
// Harness
// ----------------------------------------------------------------------------

static float maxAbsDiff(const float* d_a, const float* d_b, int m) {
    std::vector<float> a(m), b(m);
    cudaMemcpy(a.data(), d_a, m * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_b, m * sizeof(float), cudaMemcpyDeviceToHost);
    float d = 0.0f;
    for (int j = 0; j < m; ++j) d = fmaxf(d, fabsf(a[j] - b[j]));
    return d;
}

int main() {
    const float eps = 0.01f;
    const int reps = 100;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s\nAblation: beta update memory access (eps=%.2f)\n\n", prop.name, eps);

    FILE* fp = fopen("experiments/data/ablation_beta_access.csv", "w");
    if (!fp) { fprintf(stderr, "Cannot open output file\n"); return 1; }
    fprintf(fp, "variant,n,ms_per_update,speedup_vs_strided,max_abs_diff\n");

    for (int N : {1024, 2048, 4096, 8192}) {
        const int n = N, m = N;
        std::vector<float> C(static_cast<size_t>(n) * m), log_mu(n), alpha(n);
        for (int i = 0; i < n; ++i) {
            float xi = float(i) / (n - 1);
            log_mu[i] = -0.5f * (xi - 0.3f) * (xi - 0.3f) / (0.08f * 0.08f) - logf(float(n));
            alpha[i] = 0.05f * sinf(7.0f * xi);
            for (int j = 0; j < m; ++j) {
                float d = xi - float(j) / (m - 1);
                C[static_cast<size_t>(i) * m + j] = d * d;
            }
        }

        float *d_C, *d_log_mu, *d_alpha, *d_ref, *d_out, *d_work;
        cudaMalloc(&d_C, C.size() * sizeof(float));
        cudaMalloc(&d_log_mu, n * sizeof(float));
        cudaMalloc(&d_alpha, n * sizeof(float));
        cudaMalloc(&d_ref, m * sizeof(float));
        cudaMalloc(&d_out, m * sizeof(float));
        cudaMalloc(&d_work, fastsinkhorn::betaWorkspaceSize(n, m, 64) * sizeof(float));
        cudaMemcpy(d_C, C.data(), C.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_log_mu, log_mu.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_alpha, alpha.data(), n * sizeof(float), cudaMemcpyHostToDevice);

        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);

        const int chunks[] = {64, 256, 1024};
        auto run = [&](int variant, float* out) {
            switch (variant) {
                case 0: betaStrided<<<m, 256>>>(d_C, d_log_mu, d_alpha, out, n, m, eps); break;
                case 1: betaStream<<<(m + 127) / 128, 128>>>(d_C, d_log_mu, d_alpha, out, n, m, eps); break;
                default: fastsinkhorn::launchUpdateBetaChunked(
                             d_C, d_log_mu, d_alpha, out, d_work, n, m, eps, chunks[variant - 2]); break;
            }
        };
        const char* names[] = {"strided", "stream", "tiled_64", "tiled_256", "tiled_1024"};

        float base_ms = 0.0f;
        printf("N = %d\n", N);
        for (int v = 0; v < 5; ++v) {
            float* out = (v == 0) ? d_ref : d_out;
            for (int r = 0; r < 5; ++r) run(v, out);
            cudaEventRecord(t0);
            for (int r = 0; r < reps; ++r) run(v, out);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms;
            cudaEventElapsedTime(&ms, t0, t1);
            ms /= reps;
            if (v == 0) base_ms = ms;
            float diff = (v == 0) ? 0.0f : maxAbsDiff(d_ref, d_out, m);
            printf("  %-16s %8.3f ms  %5.2fx  max|diff| = %.1e\n", names[v], ms, base_ms / ms, diff);
            fprintf(fp, "%s,%d,%.4f,%.3f,%.2e\n", names[v], N, ms, base_ms / ms, diff);
        }
        printf("\n");

        cudaEventDestroy(t0); cudaEventDestroy(t1);
        cudaFree(d_C); cudaFree(d_log_mu); cudaFree(d_alpha);
        cudaFree(d_ref); cudaFree(d_out); cudaFree(d_work);
    }
    fclose(fp);
    printf("Results written to experiments/data/ablation_beta_access.csv\n");
    return 0;
}
