# Fast-Sinkhorn-CUDA

A lightweight, highly optimized C++/CUDA library for computing **regularized optimal transport** via the Sinkhorn algorithm. Features a complete mathematical derivation from measure theory and detailed GPU memory profiling.

---

## ✨ Features

- **High Performance** — Custom CUDA kernels: memory-coalesced access for both row and column reductions, single-pass LogSumExp, warp-level reductions (`__shfl_down_sync`)
- **Numerically Stable** — Log-domain Sinkhorn algorithm prevents overflow/underflow for small regularization ε
- **Complete Math** — Full derivation from the Kantorovich problem through entropic regularization to GPU-optimized algorithm ([docs/math_derivation.md](docs/math_derivation.md))
- **GPU Memory Profiling** — Built-in `cudaMemGetInfo` memory tracking and `cudaEvent` timing with formatted reports
- **Clean C++17 API** — Simple `SinkhornSolver` interface with PIMPL pattern to isolate CUDA types
- **Validated** — Test suite checked against a double-precision CPU reference (`ctest`) + cross-validation script against Python OT (POT)

## 📐 The Problem

Given two discrete probability distributions $\mu \in \Sigma_n$ and $\nu \in \Sigma_m$ with cost matrix $C \in \mathbb{R}^{n \times m}$, we solve:

$$\min_{\pi \in \Pi(\mu, \nu)} \langle C, \pi \rangle + \varepsilon \, \text{KL}(\pi \| \mu \otimes \nu)$$

The Sinkhorn algorithm finds the optimal transport plan $\pi^*$ by alternating dual potential updates:

$$\alpha_i \leftarrow -\varepsilon \cdot \text{LSE}_j\left(\frac{\beta_j - C_{ij}}{\varepsilon} + \log \nu_j\right)$$

$$\beta_j \leftarrow -\varepsilon \cdot \text{LSE}_i\left(\frac{\alpha_i - C_{ij}}{\varepsilon} + \log \mu_i\right)$$

## 🏗️ Project Structure

```
Fast-Sinkhorn-CUDA/
├── CMakeLists.txt              # CMake build system
├── README.md
├── docs/
│   └── math_derivation.md      # Complete mathematical derivation
├── include/sinkhorn/
│   ├── config.h                # Configuration & result structures
│   ├── cost_matrix.h           # Cost matrix computation API
│   ├── sinkhorn_solver.h       # Main solver interface
│   └── memory_profiler.h       # GPU profiling API
├── src/
│   ├── cost_matrix.cu          # CUDA cost matrix kernels
│   ├── sinkhorn_kernel.cu      # Core Sinkhorn CUDA kernels
│   ├── sinkhorn_solver.cpp     # Host-side solver orchestration
│   └── memory_profiler.cpp     # Memory profiling implementation
├── examples/
│   ├── basic_ot.cpp            # Basic OT example (two Gaussians)
│   └── benchmark.cpp           # Performance benchmarks
├── tests/
│   └── test_sinkhorn.cpp       # Correctness tests
└── scripts/
    └── compare_with_pot.py     # Cross-validation with Python OT
```

## 🔧 Build & Run

### Requirements
- CUDA Toolkit ≥ 11.0
- CMake ≥ 3.18
- C++17 compatible compiler

### Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Run Examples

```bash
# Basic OT between two Gaussians
./basic_ot

# Performance benchmark (N = 128 to 8192)
./benchmark

# Run correctness tests (or: ctest)
./test_sinkhorn
```

### Validate Against POT

```bash
pip install POT numpy
python ../scripts/compare_with_pot.py
```

## 📊 Performance

Measured on an NVIDIA Tesla T4 (Google Colab), ε = 0.01, mean of 10 runs, everything in one
session (`experiments/data/`). Our solver and the PyTorch baseline use the same stopping rule
(float32, L1 row-marginal error < 1e-5, checked every 20 iterations) and both run 20 iterations.

| N | Cost Matrix | Time (ms) | vs. PyTorch log-Sinkhorn (same T4, same stopping rule) | vs. POT (CPU) | vs. our first version |
|---|-------------|-----------|---------------------------------|---------------|-----------------------|
| 256 | 0.25 MB | 0.42 | 19× | 8× | 1.1× |
| 1024 | 4 MB | 0.88 | 11× | 241× | 2.5× |
| 2048 | 16 MB | 3.3 | 11× | 85× | 2.9× |
| 4096 | 64 MB | 12.1 | 12× | 99× | 3.2× |
| 8192 | 256 MB | 48.1 | 11× | 94× | 4.0× |
| 16384 | 1 GB | 211 | – | – | – |

POT runs in float64 with its own stopping rule, so that column is indicative only.
Run `./benchmark` for your hardware.

### Where the speed comes from

The first version gave each row (α update) and each column (β update) its own block. Timing
the two kernels separately (`./kernel_timing`) showed the β update was 3–4× slower than the α
update: the cost matrix is row-major, so walking down a column touches a new cache line per element.

| Change | Effect (T4) |
|--------|-------------|
| β update: each thread owns a column and a 64-row chunk, so warps read contiguous segments | β kernel 3.6–6.8× faster (`ablation_beta_access`) |
| α update and marginal error: single-pass online LogSumExp instead of a max pass plus a sum pass | full solve a further 1.1–1.5× faster |
| Both together, full solve | 2.5× (N = 1024), 2.9× (N = 2048), 4.0× (N = 8192) |

A one-thread-per-column kernel without row chunks was *slower* than the original for N ≤ 2048;
the chunking is what makes the coalesced layout pay off. For comparison, warp-shuffle reductions
versus shared-memory-only reductions were worth 1.2×.

**Known limitations**

- Single precision: the attainable marginal error has a floor (≈3e-7 for N=256, ≈2e-6 for
  N=4096, ≈4e-6 for ε=0.001). If `convergence_threshold` is below it, the solver stops when
  the error stagnates and sets `SinkhornResult::stalled`.
- Measured on one GPU model and one problem family (1D grid, Gaussian marginals, squared cost).
- The two application figures in `paper/` use synthetic data and POT's solver (no Python binding yet).

## 🧮 GPU Memory Analysis

The built-in profiler reports per-stage GPU memory consumption (illustrative output):

```
╔══════════════════════════════════════════════════════════════╗
║                  GPU Memory Profiling Report                ║
╠══════════════════════════════════════════════════════════════╣
║ GPU Total Memory:   8192.0 MB                               ║
╠══════════════════════════════════════════════════════════════╣
║ Stage                     │ Time(ms) │ Used(MB) │ Free(MB) ║
╠══════════════════════════════════════════════════════════════╣
║ After allocation          │     0.00 │    272.1 │   7919.9 ║
║ Before iterations         │     0.00 │    272.1 │   7919.9 ║
║ After iterations          │    15.32 │    272.1 │   7919.9 ║
╠══════════════════════════════════════════════════════════════╣
║ Peak Memory Usage:   272.1 MB                              ║
╚══════════════════════════════════════════════════════════════╝
```

## 🔬 Key Implementation Details

### Why Log-Domain?

Standard Sinkhorn uses the Gibbs kernel $K_{ij} = e^{-C_{ij}/\varepsilon}$. For $\varepsilon = 0.01$ and $C_{ij} = 1$, this gives $K_{ij} = e^{-100} \approx 10^{-44}$, which underflows in float32. The log-domain formulation avoids this entirely.

### Warp Shuffle Reduction

We use `__shfl_down_sync` for the LogSumExp reduction instead of shared memory:

```cuda
__device__ float warpReduceMax(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    return val;
}
```

Advantages: no bank conflicts and no `__syncthreads` inside a warp. Measured effect on the full solve: 1.2× faster than a shared-memory-only reduction (T4, N=2048).

### Convergence Strategy

We check convergence every 10 iterations (configurable) to avoid frequent GPU→CPU synchronization:

```
Iteration 10: marginal error = 1.23e-02
Iteration 20: marginal error = 4.56e-04
...
Iteration 80: marginal error = 8.90e-07  → CONVERGED
```

## 📚 References

1. Cuturi, M. (2013). *Sinkhorn Distances: Lightspeed Computation of Optimal Transport.* NeurIPS.
2. Peyré, G. & Cuturi, M. (2019). *Computational Optimal Transport.* [arXiv:1803.00567](https://arxiv.org/abs/1803.00567)
3. Schmitzer, B. (2019). *Stabilized Sparse Scaling Algorithms for Entropy Regularized Transport Problems.* SIAM J. Sci. Comput.

## 📄 License

MIT License
