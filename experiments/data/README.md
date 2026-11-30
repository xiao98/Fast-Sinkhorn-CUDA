# Experiment data

All files are measurements on an NVIDIA Tesla T4 (Google Colab, CUDA 13.0). Nothing here is
synthetic; `generate_mock_data.py` writes to `mock/`, which is git-ignored.

**Session A** — one Colab session, library at the current kernels:

| File | Produced by |
|------|-------------|
| `baseline_ours.csv`, `scaling_ours.csv`, `ablation_checkinterval.csv` | `bench_ours`, `scaling_experiment`, `ablation_check_interval` |
| `ablation_kernel_versions.csv` | `bench_ours` built from three commits (`2e5cf45`; `77d5091` with `kBetaRowChunk = 64`; current) |
| `ablation_beta_access.csv`, `kernel_timing.csv` | `ablation_beta_access`, `kernel_timing` |
| `stability_*.csv`, `convergence_profile.csv` | `stability_epsilon`, `convergence_profile` |
| `baseline_pytorch.csv` | `bench_pytorch_sinkhorn.py` (float32, threshold 1e-5, check every 20: same rule as `bench_ours`) |
| `baseline_pytorch_f64.csv` | same with `--dtype float64` |
| `baseline_geomloss.csv`, `baseline_pot_cpu.csv` | `bench_geomloss.py`, `bench_pot.py` (own settings) |
| `ablation_results.csv` | `merge_ablation.py` from the files above |

**Earlier session**, first kernel version (one block per row and per column, two-pass LogSumExp):

| File | Produced by |
|------|-------------|
| `ablation_warp.csv`, `ablation_blocksize.csv` | `ablation_warp_shuffle`, `ablation_block_size` (self-contained copies of the first-version kernels) |
| `ablation_logdomain.csv` | `ablation_log_domain` |

The "column update is 3.2–4.0× slower than the row update" figure quoted in the README and the
paper was measured with `kernel_timing` on the first kernel version in that earlier session.
