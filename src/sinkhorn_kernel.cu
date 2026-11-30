/**
 * @file sinkhorn_kernel.cu
 * @brief Core CUDA kernels for the Log-domain Sinkhorn algorithm.
 *
 * This file implements the performance-critical GPU kernels for solving
 * the entropic regularized optimal transport problem. Key optimizations:
 *
 *   1. Log-domain computation — prevents numerical overflow/underflow
 *      by operating on log-potentials instead of raw scaling factors.
 *
 *   2. Warp-level reductions — uses __shfl_down_sync for fast in-warp
 *      LogSumExp reductions; shared memory is only used to combine the
 *      per-warp results (one slot per warp).
 *
 *   3. Coalesced access in both directions — the α update gives each row a
 *      block (rows are contiguous); the β update gives each thread a column
 *      and a chunk of rows, so warps read contiguous segments of the
 *      row-major cost matrix instead of striding down a column.
 *
 * Mathematical background:
 *   The Sinkhorn algorithm solves: min_{π ∈ Π(μ,ν)} <C, π> + ε·KL(π | μ⊗ν)
 *   In log-domain, the dual updates become:
 *     α_i = -ε · log( Σ_j exp((β_j - C_{ij}) / ε) · ν_j )
 *     β_j = -ε · log( Σ_i exp((α_i - C_{ij}) / ε) · μ_i )
 *
 *   Using the LogSumExp trick for numerical stability:
 *     log(Σ exp(x_k)) = max(x) + log(Σ exp(x_k - max(x)))
 */

#include "sinkhorn/config.h"
#include "cuda_check.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>

namespace fastsinkhorn {

// ============================================================================
// Device Helper: Warp-level Reduction
// ============================================================================

/**
 * @brief Warp-level maximum reduction using shuffle instructions.
 *
 * All threads in a warp cooperate to find the maximum value.
 * This is much faster than shared memory based reductions for
 * intra-warp communication (no __syncthreads needed).
 *
 * @param val Input value from each thread
 * @return Maximum across all threads in the warp
 */
__device__ __forceinline__ float warpReduceMax(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

/**
 * @brief Warp-level sum reduction using shuffle instructions.
 * @param val Input value from each thread
 * @return Sum across all threads in the warp
 */
__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// ============================================================================
// Block-level Reduction via Shared Memory
// ============================================================================

/**
 * @brief Block-level maximum reduction.
 *
 * First does warp-level reduction, then uses shared memory to combine
 * results across warps within a block.
 */
__device__ float blockReduceMax(float val) {
    __shared__ float shared[32];  // One slot per warp (max 1024 threads = 32 warps)
    int lane = threadIdx.x % kWarpSize;
    int wid  = threadIdx.x / kWarpSize;

    val = warpReduceMax(val);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    // First warp reduces across all warps
    int numWarps = (blockDim.x + kWarpSize - 1) / kWarpSize;
    val = (threadIdx.x < numWarps) ? shared[threadIdx.x] : -FLT_MAX;
    if (wid == 0) val = warpReduceMax(val);

    return val;
}

/**
 * @brief Block-level sum reduction.
 */
__device__ float blockReduceSum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % kWarpSize;
    int wid  = threadIdx.x / kWarpSize;

    val = warpReduceSum(val);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    int numWarps = (blockDim.x + kWarpSize - 1) / kWarpSize;
    val = (threadIdx.x < numWarps) ? shared[threadIdx.x] : 0.0f;
    if (wid == 0) val = warpReduceSum(val);

    return val;
}

// ============================================================================
// Online LogSumExp
// ============================================================================

/**
 * @brief Fold one value into a running LogSumExp state.
 *
 * Maintains mx = max of the values seen and s = Σ exp(x_k - mx), so the
 * matrix is read once instead of twice (max pass + sum pass).
 * Start from mx = -FLT_MAX, s = 0; the result is mx + log(s).
 */
__device__ __forceinline__ void onlineLogSumExp(float& mx, float& s, float x) {
    if (x > mx) { s = s * expf(mx - x) + 1.0f; mx = x; }
    else        { s += expf(x - mx); }
}

// ============================================================================
// Core Sinkhorn Kernels
// ============================================================================

/**
 * @brief Update α (source dual potential) — one row per block.
 *
 * For each row i:
 *   α_i = -ε · LogSumExp_j( (β_j - C_{ij}) / ε + log(ν_j) )
 *
 * Uses the numerically stable LogSumExp:
 *   LSE(x) = max(x) + log(Σ exp(x_k - max(x)))
 *
 * Each block processes one row i. Every thread folds its share of the row
 * into an online (max, sum) pair in a single pass; the block then reduces
 * the maxima, rescales the partial sums to the row max and reduces those.
 *
 * @param[in]     C       Cost matrix [n × m]
 * @param[in]     log_nu  Log of target distribution [m]
 * @param[in]     beta    Current β potentials [m]
 * @param[out]    alpha   Updated α potentials [n]
 * @param[in]     n, m    Distribution sizes
 * @param[in]     eps     Regularization parameter ε
 */
__global__ void updateAlphaKernel(
    const float* __restrict__ C,
    const float* __restrict__ log_nu,
    const float* __restrict__ beta,
    float*       __restrict__ alpha,
    int n, int m, float eps)
{
    const int i = blockIdx.x;  // Row index
    if (i >= n) return;

    const float inv_eps = 1.0f / eps;
    const float* Ci = C + static_cast<size_t>(i) * m;  // Pointer to row i of cost matrix

    // ---- Single pass: per-thread online LogSumExp (max, sum of exp(x - max)) ----
    float thread_max = -FLT_MAX;
    float thread_sum = 0.0f;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        float val = (beta[j] - Ci[j]) * inv_eps + log_nu[j];
        onlineLogSumExp(thread_max, thread_sum, val);
    }
    float row_max = blockReduceMax(thread_max);

    // Broadcast max to all threads
    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();
    row_max = s_max;

    // ---- Rescale each thread's partial sum to the row max and reduce ----
    float row_sum = blockReduceSum(thread_sum * expf(thread_max - row_max));

    // ---- Write result ----
    if (threadIdx.x == 0) {
        alpha[i] = -eps * (row_max + logf(fmaxf(row_sum, 1e-30f)));
    }
}

/**
 * @brief Update β (target dual potential), pass 1: partial LogSumExp.
 *
 * For each column j:
 *   β_j = -ε · LogSumExp_i( (α_i - C_{ij}) / ε + log(μ_i) )
 *
 * C is row-major, so a column is strided in memory. Instead of giving each
 * column its own block (every thread then touches a different cache line),
 * each thread owns one column and a chunk of rows: the threads of a warp own
 * adjacent columns and walk down the rows together, so every load of C is a
 * contiguous, coalesced segment.
 *
 * Grid:  (ceil(m / blockDim.x), ceil(n / chunk))
 * Each thread reduces its rows with an online LogSumExp (running max mx and
 * sum s of exp(x - mx)) and writes the pair to
 *   part[r*m + j] = mx,  part[(R + r)*m + j] = s      (R = number of chunks)
 */
__global__ void updateBetaPartialKernel(
    const float* __restrict__ C,
    const float* __restrict__ log_mu,
    const float* __restrict__ alpha,
    float*       __restrict__ part,
    int n, int m, float eps, int chunk)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;  // Column index
    if (j >= m) return;

    const int r  = blockIdx.y;                            // Row chunk index
    const int R  = gridDim.y;
    const int i0 = r * chunk;
    const int i1 = min(n, i0 + chunk);
    const float inv_eps = 1.0f / eps;

    float mx = -FLT_MAX;
    float s  = 0.0f;
    for (int i = i0; i < i1; ++i) {
        float x = (alpha[i] - C[static_cast<size_t>(i) * m + j]) * inv_eps + log_mu[i];
        onlineLogSumExp(mx, s, x);
    }

    part[static_cast<size_t>(r) * m + j]     = mx;
    part[static_cast<size_t>(R + r) * m + j] = s;
}

/**
 * @brief Update β, pass 2: combine the per-chunk (max, sum) pairs.
 *
 * One thread per column: M = max_r mx_r, S = Σ_r s_r · exp(mx_r - M),
 * β_j = -ε · (M + log S).
 */
__global__ void updateBetaCombineKernel(
    const float* __restrict__ part,
    float*       __restrict__ beta,
    int m, int R, float eps)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;

    float M = -FLT_MAX;
    for (int r = 0; r < R; ++r)
        M = fmaxf(M, part[static_cast<size_t>(r) * m + j]);

    float S = 0.0f;
    for (int r = 0; r < R; ++r)
        S += part[static_cast<size_t>(R + r) * m + j]
           * expf(part[static_cast<size_t>(r) * m + j] - M);

    beta[j] = -eps * (M + logf(fmaxf(S, 1e-30f)));
}

// ============================================================================
// Marginal Error Computation
// ============================================================================

/**
 * @brief Compute the row marginal of the transport plan for convergence check.
 *
 * Transport plan: π_{ij} = exp( (α_i + β_j - C_{ij}) / ε ) · μ_i · ν_j
 * Row marginal:   r_i = Σ_j π_{ij}
 *
 * We compute in log-domain: log(r_i) = log(μ_i) + LSE_j( (α_i + β_j - C_{ij})/ε + log(ν_j) )
 * Then: error = Σ_i |r_i - μ_i|
 */
__global__ void computeMarginalErrorKernel(
    const float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ log_mu,
    const float* __restrict__ log_nu,
    const float* __restrict__ mu,
    float*       __restrict__ errors,  // Per-row |r_i - μ_i|
    int n, int m, float eps)
{
    const int i = blockIdx.x;
    if (i >= n) return;

    const float inv_eps = 1.0f / eps;
    const float* Ci = C + static_cast<size_t>(i) * m;

    // LogSumExp over j (single pass, see updateAlphaKernel)
    float thread_max = -FLT_MAX;
    float thread_sum = 0.0f;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        float val = (alpha[i] + beta[j] - Ci[j]) * inv_eps + log_nu[j];
        onlineLogSumExp(thread_max, thread_sum, val);
    }
    float row_max = blockReduceMax(thread_max);

    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();
    row_max = s_max;

    float row_sum = blockReduceSum(thread_sum * expf(thread_max - row_max));

    if (threadIdx.x == 0) {
        // r_i = μ_i · exp(LSE) → in log: log_mu[i] + row_max + log(row_sum)
        float log_ri = log_mu[i] + row_max + logf(fmaxf(row_sum, 1e-30f));
        float ri = expf(log_ri);
        errors[i] = fabsf(ri - mu[i]);
    }
}

// ============================================================================
// Transport Cost Computation
// ============================================================================

/**
 * @brief Compute the OT cost: Σ_{ij} C_{ij} · π_{ij}
 *
 * In log domain: π_{ij} = exp((α_i + β_j - C_{ij})/ε) · μ_i · ν_j
 * Cost = Σ_{ij} C_{ij} · π_{ij}
 *
 * One block per row i, reduce over columns.
 */
__global__ void computeTransportCostKernel(
    const float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ log_mu,
    const float* __restrict__ log_nu,
    float*       __restrict__ row_costs,  // Partial cost per row
    int n, int m, float eps)
{
    const int i = blockIdx.x;
    if (i >= n) return;

    const float inv_eps = 1.0f / eps;
    const float* Ci = C + static_cast<size_t>(i) * m;

    float thread_cost = 0.0f;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        float log_pi = (alpha[i] + beta[j] - Ci[j]) * inv_eps
                      + log_mu[i] + log_nu[j];
        float pi_ij = expf(log_pi);
        thread_cost += Ci[j] * pi_ij;
    }

    float row_cost = blockReduceSum(thread_cost);

    if (threadIdx.x == 0) {
        row_costs[i] = row_cost;
    }
}

/**
 * @brief Kernel to compute the transport plan matrix π.
 *
 * π_{ij} = exp( (α_i + β_j - C_{ij}) / ε ) · μ_i · ν_j
 */
__global__ void computeTransportPlanKernel(
    const float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ log_mu,
    const float* __restrict__ log_nu,
    float*       __restrict__ pi,
    int n, int m, float eps)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n || j >= m) return;

    float log_pi = (alpha[i] + beta[j] - C[static_cast<size_t>(i) * m + j]) / eps
                  + log_mu[i] + log_nu[j];
    pi[static_cast<size_t>(i) * m + j] = expf(log_pi);
}

// ============================================================================
// Simple Reduction Kernel (for summing arrays)
// ============================================================================

/**
 * @brief Sum all elements of an array.
 */
__global__ void sumReduceKernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int n)
{
    float thread_sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        thread_sum += input[i];
    }
    float total = blockReduceSum(thread_sum);
    if (threadIdx.x == 0) {
        output[0] = total;
    }
}

// ============================================================================
// Host-callable Wrapper Functions
// ============================================================================

// These are declared extern "C++" and called from sinkhorn_solver.cpp

void launchUpdateAlpha(
    const float* d_C, const float* d_log_nu, const float* d_beta,
    float* d_alpha, int n, int m, float eps)
{
    updateAlphaKernel<<<n, kBlockSize>>>(d_C, d_log_nu, d_beta, d_alpha, n, m, eps);
    CUDA_CHECK(cudaGetLastError());
}

size_t betaWorkspaceSize(int n, int m, int chunk) {
    const size_t R = (static_cast<size_t>(n) + chunk - 1) / chunk;
    return 2 * R * m;
}

size_t betaWorkspaceSize(int n, int m) {
    return betaWorkspaceSize(n, m, kBetaRowChunk);
}

void launchUpdateBetaChunked(
    const float* d_C, const float* d_log_mu, const float* d_alpha,
    float* d_beta, float* d_work, int n, int m, float eps, int chunk)
{
    const int R = (n + chunk - 1) / chunk;
    const int col_blocks = (m + kBetaColBlock - 1) / kBetaColBlock;

    updateBetaPartialKernel<<<dim3(col_blocks, R), kBetaColBlock>>>(
        d_C, d_log_mu, d_alpha, d_work, n, m, eps, chunk);
    CUDA_CHECK(cudaGetLastError());

    updateBetaCombineKernel<<<col_blocks, kBetaColBlock>>>(d_work, d_beta, m, R, eps);
    CUDA_CHECK(cudaGetLastError());
}

void launchUpdateBeta(
    const float* d_C, const float* d_log_mu, const float* d_alpha,
    float* d_beta, float* d_work, int n, int m, float eps)
{
    launchUpdateBetaChunked(d_C, d_log_mu, d_alpha, d_beta, d_work, n, m, eps, kBetaRowChunk);
}

float launchComputeMarginalError(
    const float* d_C, const float* d_alpha, const float* d_beta,
    const float* d_log_mu, const float* d_log_nu, const float* d_mu,
    float* d_errors, float* d_scalar,
    int n, int m, float eps)
{
    computeMarginalErrorKernel<<<n, kBlockSize>>>(
        d_C, d_alpha, d_beta, d_log_mu, d_log_nu, d_mu, d_errors, n, m, eps);
    CUDA_CHECK(cudaGetLastError());

    sumReduceKernel<<<1, kBlockSize>>>(d_errors, d_scalar, n);
    CUDA_CHECK(cudaGetLastError());

    float error;
    CUDA_CHECK(cudaMemcpy(&error, d_scalar, sizeof(float), cudaMemcpyDeviceToHost));
    return error;
}

float launchComputeTransportCost(
    const float* d_C, const float* d_alpha, const float* d_beta,
    const float* d_log_mu, const float* d_log_nu,
    float* d_row_costs, float* d_scalar,
    int n, int m, float eps)
{
    computeTransportCostKernel<<<n, kBlockSize>>>(
        d_C, d_alpha, d_beta, d_log_mu, d_log_nu, d_row_costs, n, m, eps);
    CUDA_CHECK(cudaGetLastError());

    sumReduceKernel<<<1, kBlockSize>>>(d_row_costs, d_scalar, n);
    CUDA_CHECK(cudaGetLastError());

    float cost;
    CUDA_CHECK(cudaMemcpy(&cost, d_scalar, sizeof(float), cudaMemcpyDeviceToHost));
    return cost;
}

void launchComputeTransportPlan(
    const float* d_C, const float* d_alpha, const float* d_beta,
    const float* d_log_mu, const float* d_log_nu, float* d_pi,
    int n, int m, float eps)
{
    dim3 block(kTileSize, kTileSize);
    dim3 grid((m + kTileSize - 1) / kTileSize,
              (n + kTileSize - 1) / kTileSize);

    computeTransportPlanKernel<<<grid, block>>>(
        d_C, d_alpha, d_beta, d_log_mu, d_log_nu, d_pi, n, m, eps);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace fastsinkhorn
