#pragma once
/**
 * @file config.h
 * @brief Configuration structures and constants for the Sinkhorn solver.
 *
 * This header defines all tunable parameters for the regularized optimal
 * transport computation, including regularization strength, convergence
 * criteria, and CUDA execution parameters.
 */

#include <cstddef>
#include <limits>

namespace fastsinkhorn {

// ============================================================================
// Numerical Constants
// ============================================================================

/// Machine epsilon for float, used in convergence checks
constexpr float kFloatEps = 1e-7f;

/// Default regularization parameter epsilon
constexpr float kDefaultEpsilon = 1e-2f;

/// Maximum safe value for exponential to avoid overflow
constexpr float kMaxExpArg = 80.0f;

// ============================================================================
// CUDA Execution Parameters
// ============================================================================

/// Number of threads per block for 1D kernels
constexpr int kBlockSize = 256;

/// Block edge for 2D element-wise kernels (cost matrix, transport plan)
constexpr int kTileSize = 32;

/// Warp size (NVIDIA GPUs)
constexpr int kWarpSize = 32;

/// β update: columns per block, and rows reduced by each thread
constexpr int kBetaColBlock = 128;
constexpr int kBetaRowChunk = 256;

// ============================================================================
// Solver Configuration
// ============================================================================

/**
 * @brief Configuration parameters for the Sinkhorn solver.
 *
 * Controls the behavior of the entropic regularized optimal transport solver.
 * The regularization parameter ε controls the trade-off between approximation
 * quality and convergence speed:
 *   - Small ε → closer to exact OT, but slower convergence
 *   - Large ε → faster convergence, but blurrier transport plan
 */
struct SinkhornConfig {
    /// Regularization parameter ε for entropic regularization.
    /// The regularized problem is: min_{π ∈ Π(μ,ν)} <C, π> + ε·KL(π | μ⊗ν)
    float epsilon = kDefaultEpsilon;

    /// Maximum number of Sinkhorn iterations
    int max_iterations = 1000;

    /// Convergence threshold on marginal constraint violation.
    /// Stops when ||π·1 - μ||₁ < threshold.
    /// The solver works in float32, so the attainable error has a floor that
    /// grows with problem size and 1/ε (measured on a T4: ~3e-7 for n=256,
    /// ε=0.1; ~2e-6 for n=4096; ~4e-6 for ε=0.001). If the threshold is below
    /// that floor the solver stops once the error stagnates and sets
    /// SinkhornResult::stalled instead of converged.
    float convergence_threshold = 1e-6f;

    /// Check convergence every N iterations (avoid frequent GPU→CPU transfers)
    int convergence_check_interval = 10;

    /// Enable detailed GPU memory profiling
    bool enable_profiling = false;

    /// Verbose output (iteration-level convergence info)
    bool verbose = false;
};

/**
 * @brief Result structure returned by the Sinkhorn solver.
 */
struct SinkhornResult {
    /// Regularized optimal transport cost: <C, π*>
    float transport_cost = 0.0f;

    /// Regularized OT distance (including entropy term):
    /// <C, π*> + ε·KL(π* | μ⊗ν)
    float sinkhorn_distance = 0.0f;

    /// Number of iterations performed
    int iterations = 0;

    /// Row-marginal violation ||π·1 - μ||₁ at the last convergence check
    float marginal_error = 0.0f;

    /// Whether the marginal error dropped below convergence_threshold
    bool converged = false;

    /// True if the solver stopped early because the marginal error (already
    /// below 1e-3) stopped improving while still above convergence_threshold.
    /// This is the float32 precision floor: the potentials are as accurate as
    /// single precision allows for this problem.
    bool stalled = false;

    /// Total GPU computation time in milliseconds
    float elapsed_ms = 0.0f;

    /// Peak device memory in use (bytes, whole GPU as seen by cudaMemGetInfo).
    /// Only filled when enable_profiling is set.
    size_t peak_memory_bytes = 0;
};

} // namespace fastsinkhorn
