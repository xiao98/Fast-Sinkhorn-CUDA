/**
 * @file stability_epsilon.cpp
 * @brief Numerical stability experiment: sweep epsilon from large to small.
 *
 * Compares the log-domain GPU solver with a standard-domain (Gibbs kernel,
 * float32, CPU) reference across a range of epsilon values and cost scales.
 * Records whether each method converges, fails to converge, or breaks down
 * numerically (kernel underflow / non-finite scaling vectors).
 *
 * Output: experiments/data/stability_epsilon.csv
 *         experiments/data/stability_largecost.csv
 */

#include "sinkhorn/sinkhorn_solver.h"
#include "sinkhorn/config.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>
#include <cmath>
#include <vector>
#include <numeric>

using namespace fastsinkhorn;

// ============================================================================
// Standard-domain Sinkhorn (float32, CPU): u = mu / (K v), v = nu / (K^T u)
// ============================================================================

struct StandardResult {
    float transport_cost = NAN;
    float marginal_error = NAN;
    int iterations = 0;
    bool converged = false;
    bool failed = false;   // Gibbs kernel underflow or non-finite scalings
    float time_ms = 0.0f;
};

StandardResult runStandardDomain(
    const std::vector<float>& mu, const std::vector<float>& nu,
    const std::vector<float>& C, int n, int m, float eps,
    int max_iter, float threshold)
{
    StandardResult res;
    auto start = std::chrono::high_resolution_clock::now();

    std::vector<float> K(static_cast<size_t>(n) * m);
    for (size_t k = 0; k < K.size(); ++k) K[k] = expf(-C[k] / eps);
    std::vector<float> u(n, 1.0f), v(m, 1.0f);

    auto rowError = [&]() {
        float error = 0.0f;
        for (int i = 0; i < n; ++i) {
            float row = 0.0f;
            for (int j = 0; j < m; ++j) row += K[static_cast<size_t>(i) * m + j] * v[j];
            error += fabsf(u[i] * row - mu[i]);
        }
        return error;
    };

    int iter = 0;
    for (; iter < max_iter; ++iter) {
        for (int i = 0; i < n && !res.failed; ++i) {
            float Kv = 0.0f;
            for (int j = 0; j < m; ++j) Kv += K[static_cast<size_t>(i) * m + j] * v[j];
            u[i] = mu[i] / Kv;
            if (!std::isfinite(u[i])) res.failed = true;
        }
        for (int j = 0; j < m && !res.failed; ++j) {
            float Ku = 0.0f;
            for (int i = 0; i < n; ++i) Ku += K[static_cast<size_t>(i) * m + j] * u[i];
            v[j] = nu[j] / Ku;
            if (!std::isfinite(v[j])) res.failed = true;
        }
        if (res.failed) break;
        if ((iter + 1) % 10 == 0) {
            res.marginal_error = rowError();
            if (!std::isfinite(res.marginal_error)) { res.failed = true; break; }
            if (res.marginal_error < threshold) { res.converged = true; ++iter; break; }
        }
    }
    res.iterations = iter;

    if (!res.failed) {
        double cost = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j) {
                size_t k = static_cast<size_t>(i) * m + j;
                cost += static_cast<double>(C[k]) * u[i] * K[k] * v[j];
            }
        res.transport_cost = static_cast<float>(cost);
        if (!std::isfinite(res.transport_cost)) res.failed = true;
    }
    if (res.failed) {
        res.transport_cost = NAN;
        res.marginal_error = NAN;
        res.converged = false;
    }
    auto end = std::chrono::high_resolution_clock::now();
    res.time_ms = std::chrono::duration<float, std::milli>(end - start).count();
    return res;
}

std::vector<float> makeGaussian(int n, float center, float sigma) {
    std::vector<float> dist(n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float x = static_cast<float>(i) / (n - 1);
        float val = expf(-0.5f * (x - center) * (x - center) / (sigma * sigma));
        dist[i] = val;
        sum += val;
    }
    for (int i = 0; i < n; ++i) dist[i] /= sum;
    return dist;
}

int main() {
    const int N = 512;
    const int max_iter = 5000;
    const float threshold = 1e-5f;  // float32 marginals cannot resolve much below this

    std::vector<float> epsilons = {
        1.0f, 0.5f, 0.1f, 0.05f, 0.01f, 0.005f, 0.001f, 0.0005f, 0.0001f
    };

    auto mu = makeGaussian(N, 0.3f, 0.08f);
    auto nu = makeGaussian(N, 0.7f, 0.08f);

    std::vector<float> C(N * N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float xi = float(i) / (N - 1), yj = float(j) / (N - 1);
            C[i * N + j] = (xi - yj) * (xi - yj);
        }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s\n", prop.name);
    printf("Stability Experiment: epsilon sweep (N=%d)\n\n", N);

    FILE* fp = fopen("experiments/data/stability_epsilon.csv", "w");
    if (!fp) { fprintf(stderr, "Cannot open output file\n"); return 1; }
    fprintf(fp, "method,n,epsilon,time_ms,iterations,transport_cost,marginal_error,converged,has_nan\n");

    for (float eps : epsilons) {
        printf("epsilon = %.5f: ", eps);

        SinkhornConfig config;
        config.epsilon = eps;
        config.max_iterations = max_iter;
        config.convergence_threshold = threshold;
        config.convergence_check_interval = 10;
        config.verbose = false;

        SinkhornSolver solver(config);
        auto result = solver.solve(mu, nu, C, N, N);

        // Check for NaN in result
        bool has_nan = std::isnan(result.transport_cost) || std::isinf(result.transport_cost);

        fprintf(fp, "log_domain,%d,%.6f,%.3f,%d,%.6f,%.2e,%d,%d\n",
                N, eps, result.elapsed_ms, result.iterations,
                result.transport_cost, result.marginal_error,
                (result.converged && !has_nan) ? 1 : 0,
                has_nan ? 1 : 0);

        auto std_res = runStandardDomain(mu, nu, C, N, N, eps, max_iter, threshold);
        fprintf(fp, "standard_domain,%d,%.6f,%.3f,%d,%.6f,%.2e,%d,%d\n",
                N, eps, std_res.time_ms, std_res.iterations,
                std_res.transport_cost, std_res.marginal_error,
                std_res.converged ? 1 : 0, std_res.failed ? 1 : 0);
        printf("[standard: %s] ", std_res.failed ? "breakdown" :
               (std_res.converged ? "converged" : "not converged"));

        if (has_nan)
            printf("NaN! (failed)\n");
        else if (result.converged)
            printf("converged in %d iters, cost=%.6f, time=%.2fms\n",
                   result.iterations, result.transport_cost, result.elapsed_ms);
        else
            printf("did not converge (%d iters), error=%.2e\n",
                   result.iterations, result.marginal_error);
    }

    fclose(fp);
    printf("\nResults written to experiments/data/stability_epsilon.csv\n");

    // ------------------------------------------------------------------
    // Cost-scale sweep: scale the cost matrix so that max(C) = max_cost
    // ------------------------------------------------------------------
    FILE* fc = fopen("experiments/data/stability_largecost.csv", "w");
    if (!fc) { fprintf(stderr, "Cannot open output file\n"); return 1; }
    fprintf(fc, "method,n,epsilon,max_cost,converged,has_nan,transport_cost,marginal_error\n");

    printf("\nStability Experiment: cost-scale sweep (N=%d)\n\n", N);
    for (float max_cost : {1.0f, 10.0f, 100.0f, 1000.0f}) {
        std::vector<float> Cs(C.size());
        for (size_t k = 0; k < C.size(); ++k) Cs[k] = C[k] * max_cost;

        for (float eps : {0.1f, 0.01f, 0.001f}) {
            SinkhornConfig config;
            config.epsilon = eps;
            config.max_iterations = max_iter;
            config.convergence_threshold = threshold;
            config.convergence_check_interval = 10;

            SinkhornSolver solver(config);
            auto r = solver.solve(mu, nu, Cs, N, N);
            bool log_nan = !std::isfinite(r.transport_cost) || !std::isfinite(r.marginal_error);
            fprintf(fc, "log_domain,%d,%.6f,%.0f,%d,%d,%.6f,%.2e\n",
                    N, eps, max_cost, (r.converged && !log_nan) ? 1 : 0, log_nan ? 1 : 0,
                    r.transport_cost, r.marginal_error);

            auto s = runStandardDomain(mu, nu, Cs, N, N, eps, max_iter, threshold);
            fprintf(fc, "standard_domain,%d,%.6f,%.0f,%d,%d,%.6f,%.2e\n",
                    N, eps, max_cost, s.converged ? 1 : 0, s.failed ? 1 : 0,
                    s.transport_cost, s.marginal_error);

            auto status = [](bool conv, bool bad) {
                return bad ? "breakdown" : (conv ? "converged" : "not converged");
            };
            printf("max(C)=%6.0f eps=%.3f  log: %-13s  standard: %s\n",
                   max_cost, eps, status(r.converged, log_nan), status(s.converged, s.failed));
        }
    }
    fclose(fc);
    printf("\nResults written to experiments/data/stability_largecost.csv\n");
    return 0;
}
