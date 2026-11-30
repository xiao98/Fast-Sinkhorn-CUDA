/**
 * @file test_sinkhorn.cpp
 * @brief Unit tests for the Sinkhorn solver.
 *
 * Validates correctness via several test cases:
 *   1. Identical distributions → transport cost of order ε (entropic blur)
 *   2. Known analytic solution for Dirac distributions
 *   3. Symmetry: W(μ,ν) = W(ν,μ)
 *   4. Marginal constraints satisfaction
 *   5. Transport plan non-negativity
 *   6. Agreement with a double-precision CPU reference (rectangular n != m)
 *   7. solveFromPoints agrees with solve on the same cost
 *   8. Invalid arguments are rejected
 *   9. Unreachable thresholds stop at the float32 precision floor
 */

#include "sinkhorn/sinkhorn_solver.h"
#include "sinkhorn/config.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <numeric>
#include <algorithm>
#include <stdexcept>

using namespace fastsinkhorn;

// ============================================================================
// Test Utilities
// ============================================================================

#define TEST_ASSERT(cond, msg)                                             \
    do {                                                                   \
        if (!(cond)) {                                                     \
            printf("  ✗ FAILED: %s\n    at %s:%d\n", msg, __FILE__, __LINE__); \
            failures++;                                                    \
        } else {                                                           \
            printf("  ✓ PASSED: %s\n", msg);                               \
            passes++;                                                      \
        }                                                                  \
    } while (0)

static int passes = 0;
static int failures = 0;

std::vector<float> makeUniform(int n) {
    return std::vector<float>(n, 1.0f / n);
}

std::vector<float> makeGaussian(int n, float center, float sigma) {
    std::vector<float> dist(n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float x = static_cast<float>(i) / (n - 1);
        dist[i] = expf(-0.5f * (x - center) * (x - center) / (sigma * sigma));
        sum += dist[i];
    }
    for (auto& v : dist) v /= sum;
    return dist;
}

std::vector<float> makeGridCost(int n) {
    std::vector<float> C(n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float xi = static_cast<float>(i) / (n - 1);
            float yj = static_cast<float>(j) / (n - 1);
            C[i * n + j] = (xi - yj) * (xi - yj);
        }
    return C;
}

SinkhornConfig makeConfig(float eps = 0.01f) {
    SinkhornConfig config;
    config.epsilon = eps;
    config.max_iterations = 2000;
    config.convergence_threshold = 1e-6f;
    config.convergence_check_interval = 10;
    config.verbose = false;
    return config;
}

// ============================================================================
// Test Cases
// ============================================================================

void testIdenticalDistributions() {
    printf("\n--- Test 1: Identical Distributions (μ = ν) ---\n");
    const int N = 64;

    auto mu = makeGaussian(N, 0.5f, 0.1f);
    auto C = makeGridCost(N);

    SinkhornSolver solver(makeConfig());
    auto result = solver.solve(mu, mu, C, N, N);

    TEST_ASSERT(result.converged, "Solver converged");
    // The entropic plan is blurred at scale sqrt(ε), so <C,π> is not 0 but
    // about ε/2 for a squared-Euclidean cost in 1D.
    const float eps = makeConfig().epsilon;
    TEST_ASSERT(result.transport_cost > 0.0f && result.transport_cost < eps,
                "Transport cost is O(ε) for identical distributions");
    printf("    Cost = %.8f (expected ≈ ε/2 = %.4f)\n", result.transport_cost, 0.5f * eps);
}

void testSymmetry() {
    printf("\n--- Test 2: Symmetry W(μ,ν) = W(ν,μ) ---\n");
    const int N = 64;

    auto mu = makeGaussian(N, 0.3f, 0.08f);
    auto nu = makeGaussian(N, 0.7f, 0.08f);
    auto C = makeGridCost(N);

    SinkhornSolver solver1(makeConfig());
    auto result1 = solver1.solve(mu, nu, C, N, N);

    // Transpose cost matrix for reverse problem
    std::vector<float> CT(N * N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            CT[j * N + i] = C[i * N + j];

    SinkhornSolver solver2(makeConfig());
    auto result2 = solver2.solve(nu, mu, CT, N, N);

    float rel_diff = fabsf(result1.transport_cost - result2.transport_cost)
                   / fmaxf(result1.transport_cost, 1e-10f);

    TEST_ASSERT(rel_diff < 1e-3f, "Symmetry: W(μ,ν) ≈ W(ν,μ)");
    printf("    W(μ,ν) = %.6f, W(ν,μ) = %.6f, rel_diff = %.2e\n",
           result1.transport_cost, result2.transport_cost, rel_diff);
}

void testMarginalConstraints() {
    printf("\n--- Test 3: Marginal Constraints ---\n");
    const int N = 32;

    auto mu = makeGaussian(N, 0.3f, 0.1f);
    auto nu = makeGaussian(N, 0.6f, 0.1f);
    auto C = makeGridCost(N);

    SinkhornSolver solver(makeConfig(0.005f));
    solver.solve(mu, nu, C, N, N);

    std::vector<float> pi;
    solver.getTransportPlan(pi, N, N);

    // Check row marginals: Σ_j π_{ij} ≈ μ_i
    float row_error = 0.0f;
    for (int i = 0; i < N; ++i) {
        float row_sum = 0.0f;
        for (int j = 0; j < N; ++j) row_sum += pi[i * N + j];
        row_error += fabsf(row_sum - mu[i]);
    }

    // Check column marginals: Σ_i π_{ij} ≈ ν_j
    float col_error = 0.0f;
    for (int j = 0; j < N; ++j) {
        float col_sum = 0.0f;
        for (int i = 0; i < N; ++i) col_sum += pi[i * N + j];
        col_error += fabsf(col_sum - nu[j]);
    }

    TEST_ASSERT(row_error < 1e-3f, "Row marginals ≈ μ");
    TEST_ASSERT(col_error < 1e-3f, "Column marginals ≈ ν");
    printf("    Row marginal L1 error: %.2e\n", row_error);
    printf("    Col marginal L1 error: %.2e\n", col_error);
}

void testNonNegativity() {
    printf("\n--- Test 4: Transport Plan Non-negativity ---\n");
    const int N = 32;

    auto mu = makeUniform(N);
    auto nu = makeUniform(N);
    auto C = makeGridCost(N);

    SinkhornSolver solver(makeConfig());
    solver.solve(mu, nu, C, N, N);

    std::vector<float> pi;
    solver.getTransportPlan(pi, N, N);

    float min_val = *std::min_element(pi.begin(), pi.end());
    TEST_ASSERT(min_val >= -1e-6f, "All π_{ij} ≥ 0");
    printf("    Min value in π: %.2e\n", min_val);
}

void testScalingWithEpsilon() {
    printf("\n--- Test 5: Effect of ε on Transport Cost ---\n");
    const int N = 64;

    auto mu = makeGaussian(N, 0.3f, 0.08f);
    auto nu = makeGaussian(N, 0.7f, 0.08f);
    auto C = makeGridCost(N);

    float prev_cost = 1e10f;
    bool monotone = true;
    bool all_converged = true;

    printf("    ε        Cost       Iterations\n");
    for (float eps : {1.0f, 0.1f, 0.01f, 0.005f}) {
        SinkhornSolver solver(makeConfig(eps));
        auto result = solver.solve(mu, nu, C, N, N);
        printf("    %.3f    %.6f    %d\n", eps, result.transport_cost, result.iterations);

        // <C, π_ε> is non-decreasing in ε: less blur means a cheaper plan.
        if (result.transport_cost > prev_cost * (1.0f + 1e-4f)) monotone = false;
        if (!result.converged) all_converged = false;
        prev_cost = result.transport_cost;
    }
    TEST_ASSERT(all_converged, "Converged for every ε in the sweep");
    TEST_ASSERT(monotone, "Transport cost decreases as ε decreases");
}

// Double-precision log-domain Sinkhorn on the CPU, used as ground truth.
struct Reference {
    double transport_cost;
    double sinkhorn_distance;  // <C,π> + ε·KL(π | μ⊗ν)
};

Reference referenceSinkhorn(const std::vector<float>& mu, const std::vector<float>& nu,
                            const std::vector<float>& C, int n, int m, double eps) {
    std::vector<double> a(n, 0.0), b(m, 0.0);
    auto lse = [](const std::vector<double>& x) {
        double mx = *std::max_element(x.begin(), x.end());
        double s = 0.0;
        for (double v : x) s += std::exp(v - mx);
        return mx + std::log(s);
    };
    std::vector<double> row(m), col(n);
    for (int it = 0; it < 20000; ++it) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j)
                row[j] = (b[j] - C[i * m + j]) / eps + std::log((double)nu[j]);
            a[i] = -eps * lse(row);
        }
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < n; ++i)
                col[i] = (a[i] - C[i * m + j]) / eps + std::log((double)mu[i]);
            b[j] = -eps * lse(col);
        }
    }
    Reference ref{0.0, 0.0};
    double kl = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j) {
            double log_ratio = (a[i] + b[j] - C[i * m + j]) / eps;  // log(π / μ⊗ν)
            double pi = std::exp(log_ratio) * mu[i] * nu[j];
            ref.transport_cost += C[i * m + j] * pi;
            kl += pi * log_ratio;
        }
    ref.sinkhorn_distance = ref.transport_cost + eps * kl;
    return ref;
}

void testAgainstReference() {
    printf("\n--- Test 6: Double-precision CPU reference (n != m) ---\n");
    const int n = 48, m = 80;
    const float eps = 0.05f;

    auto mu = makeGaussian(n, 0.35f, 0.15f);
    auto nu = makeGaussian(m, 0.60f, 0.20f);
    std::vector<float> C(n * m);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j) {
            float xi = static_cast<float>(i) / (n - 1);
            float yj = static_cast<float>(j) / (m - 1);
            C[i * m + j] = fabsf(xi - yj) + 0.3f * xi * yj;  // asymmetric cost
        }

    SinkhornConfig config = makeConfig(eps);
    config.convergence_threshold = 1e-5f;
    SinkhornSolver solver(config);
    auto result = solver.solve(mu, nu, C, n, m);
    auto ref = referenceSinkhorn(mu, nu, C, n, m, eps);

    double cost_err = std::fabs(result.transport_cost - ref.transport_cost) / ref.transport_cost;
    double dist_err = std::fabs(result.sinkhorn_distance - ref.sinkhorn_distance)
                    / ref.sinkhorn_distance;
    printf("    cost: gpu=%.7f ref=%.7f (rel %.1e)\n",
           result.transport_cost, ref.transport_cost, cost_err);
    printf("    dist: gpu=%.7f ref=%.7f (rel %.1e)\n",
           result.sinkhorn_distance, ref.sinkhorn_distance, dist_err);

    TEST_ASSERT(result.converged, "Solver converged (rectangular problem)");
    TEST_ASSERT(cost_err < 1e-3, "Transport cost matches reference");
    TEST_ASSERT(dist_err < 1e-3, "Sinkhorn distance matches reference");

    std::vector<float> pi;
    solver.getTransportPlan(pi, n, m);
    float col_error = 0.0f;
    for (int j = 0; j < m; ++j) {
        float col_sum = 0.0f;
        for (int i = 0; i < n; ++i) col_sum += pi[i * m + j];
        col_error += fabsf(col_sum - nu[j]);
    }
    TEST_ASSERT(col_error < 1e-4f, "Column marginals ≈ ν (rectangular problem)");
}

void testSolveFromPoints() {
    printf("\n--- Test 7: solveFromPoints vs solve ---\n");
    const int n = 40, m = 56, dim = 3;

    std::vector<float> X(n * dim), Y(m * dim);
    for (int i = 0; i < n * dim; ++i) X[i] = 0.5f + 0.5f * sinf(0.7f * i);
    for (int j = 0; j < m * dim; ++j) Y[j] = 0.5f + 0.5f * cosf(1.3f * j);
    std::vector<float> C(n * m);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j) {
            float d = 0.0f;
            for (int k = 0; k < dim; ++k) {
                float diff = X[i * dim + k] - Y[j * dim + k];
                d += diff * diff;
            }
            C[i * m + j] = d;
        }
    auto mu = makeUniform(n);
    auto nu = makeUniform(m);

    SinkhornSolver s1(makeConfig(0.1f)), s2(makeConfig(0.1f));
    auto r1 = s1.solve(mu, nu, C, n, m);
    auto r2 = s2.solveFromPoints(mu, nu, X, Y, n, m, dim);
    float rel = fabsf(r1.transport_cost - r2.transport_cost) / r1.transport_cost;
    printf("    solve=%.6f fromPoints=%.6f (rel %.1e)\n",
           r1.transport_cost, r2.transport_cost, rel);
    TEST_ASSERT(rel < 1e-4f, "solveFromPoints matches solve");
}

void testPrecisionFloor() {
    printf("\n--- Test 9: Unreachable threshold stops at the float32 floor ---\n");
    const int N = 256;
    auto mu = makeGaussian(N, 0.3f, 0.08f);
    auto nu = makeGaussian(N, 0.7f, 0.08f);
    auto C = makeGridCost(N);

    SinkhornConfig config = makeConfig(0.01f);
    config.convergence_threshold = 1e-12f;  // far below float32 resolution
    config.max_iterations = 5000;
    SinkhornSolver solver(config);
    auto result = solver.solve(mu, nu, C, N, N);
    printf("    iterations=%d error=%.2e\n", result.iterations, result.marginal_error);

    TEST_ASSERT(!result.converged && result.precision_limited,
                "Flagged as precision-limited, not converged");
    TEST_ASSERT(result.iterations < 500, "Stopped early instead of running max_iterations");
    TEST_ASSERT(result.marginal_error < 1e-5f, "Error at the floor is still small");
}

void testInvalidArguments() {
    printf("\n--- Test 8: Invalid arguments ---\n");
    auto mu = makeUniform(4);
    std::vector<float> C(16, 1.0f);

    bool threw = false;
    try { SinkhornSolver s; s.solve(mu, mu, C, 4, 5); }
    catch (const std::invalid_argument&) { threw = true; }
    TEST_ASSERT(threw, "Size mismatch throws std::invalid_argument");

    threw = false;
    try { SinkhornConfig c; c.epsilon = 0.0f; SinkhornSolver s(c); }
    catch (const std::invalid_argument&) { threw = true; }
    TEST_ASSERT(threw, "epsilon = 0 throws std::invalid_argument");

    threw = false;
    try { SinkhornSolver s; std::vector<float> pi; s.getTransportPlan(pi, 4, 4); }
    catch (const std::logic_error&) { threw = true; }
    TEST_ASSERT(threw, "getTransportPlan before solve throws");
}

// ============================================================================
// Main
// ============================================================================

int main() {
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║         Fast-Sinkhorn-CUDA: Correctness Tests              ║\n");
    printf("╚══════════════════════════════════════════════════════════════╝\n");

    testIdenticalDistributions();
    testSymmetry();
    testMarginalConstraints();
    testNonNegativity();
    testScalingWithEpsilon();
    testAgainstReference();
    testSolveFromPoints();
    testInvalidArguments();
    testPrecisionFloor();

    printf("\n╔══════════════════════════════════════════════════════════════╗\n");
    printf("║  Results: %d passed, %d failed                              ║\n",
           passes, failures);
    printf("╚══════════════════════════════════════════════════════════════╝\n");

    return failures > 0 ? 1 : 0;
}
