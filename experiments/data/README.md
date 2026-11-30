# Experiment data

All files are measurements on an NVIDIA Tesla T4 (Google Colab). Nothing here is synthetic;
`generate_mock_data.py` writes to `mock/`, which is git-ignored.

| File | Produced by | Kernel version |
|------|-------------|----------------|
| `baseline_ours.csv`, `scaling_ours.csv`, `ablation_checkinterval.csv` | `bench_ours`, `scaling_experiment`, `ablation_check_interval` | v2 (current) |
| `ablation_beta_access.csv` | `ablation_beta_access` | v1 strided kernel vs. v2 candidates |
| `ablation_warp.csv`, `ablation_blocksize.csv`, `ablation_logdomain.csv`, `ablation_results.csv` | `ablation_*` | v1 |
| `stability_*.csv`, `convergence_profile.csv` | `stability_epsilon`, `convergence_profile` | v1 (numerics are unchanged in v2) |
| `baseline_pot_cpu.csv`, `baseline_pytorch.csv`, `baseline_geomloss.csv` | `baselines/bench_*.py` | earlier session, not re-run |

- **v1**: one block per row (alpha) and per column (beta), two passes per LogSumExp.
- **v2**: column-coalesced beta update and single-pass online LogSumExp.

The warp-shuffle and block-size ablations time self-contained copies of the v1 kernels, so they
describe the reduction primitive, not the current library. `paper/` reports the v1 numbers.
