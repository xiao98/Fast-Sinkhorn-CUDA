# Fast-Sinkhorn-CUDA

A lightweight, highly optimized C++/CUDA library for computing **regularized optimal transport** via the Sinkhorn algorithm. Features a complete mathematical derivation from measure theory and detailed GPU memory profiling.

---

## ✨ Features

- **High Performance** — Custom CUDA kernels with warp-level reductions (`__shfl_down_sync`), one block per row/column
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

Measured on an NVIDIA Tesla T4 (Google Colab), ε = 0.01, convergence threshold 1e-5
(`experiments/data/baseline_ours.csv`, mean of 10 runs):

| N | Cost Matrix | Time (ms) | Iterations | vs. PyTorch log-Sinkhorn (same T4) | vs. POT (CPU) |
|---|-------------|-----------|------------|------------------------------------|---------------|
| 256 | 0.25 MB | 0.33 | 20 | 32× | 10× |
| 1024 | 4 MB | 2.3 | 20 | 16× | 24× |
| 2048 | 16 MB | 9.8 | 20 | 14× | 26× |
| 4096 | 64 MB | 40 | 20 | 13× | 27× |
| 8192 | 256 MB | 206 | 20 | 11× | 22× |

The baselines use their own stopping rules (the PyTorch baseline runs 30 iterations), so
per iteration the speedup over PyTorch is about 7–11× for N ≥ 512. Run `./benchmark` for your hardware.

**Known limitations**

- Single precision: the attainable marginal error has a floor (≈3e-7 for N=256, ≈2e-6 for
  N=4096, ≈4e-6 for ε=0.001). If `convergence_threshold` is below it, the solver stops when
  the error stagnates and sets `SinkhornResult::stalled`.
- The β update reads the row-major cost matrix column-wise and is 3–4× slower than the
  α update (`./kernel_timing`).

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
