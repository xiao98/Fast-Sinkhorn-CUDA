#!/usr/bin/env python3
"""
Build ablation_results.csv, the single file plot_ablation.py reads (n = 2048).

  ablation_kernel_versions.csv -> full_system, two_pass_rows, first_version
      (bench_ours built from three commits of the library; see data/README.md)
  ablation_checkinterval.csv   -> check_interval_*

The warp-shuffle, block-size and log-domain ablations are not merged: the first
two time self-contained copies of the first kernel version, the third compares
against a CPU solver, so none of them is comparable with these rows.
"""

import argparse
import os
import pandas as pd

N_REF = 2048
VERSION_TO_CONFIG = {
    "coalesced_beta_single_pass": "full_system",
    "coalesced_beta": "two_pass_rows",
    "v1_strided_two_pass": "first_version",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="experiments/data")
    args = parser.parse_args()

    ver = pd.read_csv(os.path.join(args.data_dir, "ablation_kernel_versions.csv"))
    ver = ver[ver["n"] == N_REF]
    versions = pd.DataFrame({
        "config": ver["version"].map(VERSION_TO_CONFIG),
        "n": ver["n"], "epsilon": ver["epsilon"],
        "time_ms_mean": ver["time_ms_mean"], "time_ms_std": ver["time_ms_std"],
        "iterations": ver["iterations"], "converged": 1, "notes": ver["commit"],
    })
    check = pd.read_csv(os.path.join(args.data_dir, "ablation_checkinterval.csv"))
    check = check[check["n"] == N_REF]

    merged = pd.concat([versions, check], ignore_index=True)
    out = os.path.join(args.data_dir, "ablation_results.csv")
    merged.to_csv(out, index=False)
    print(f"Merged {len(merged)} rows -> {out}")


if __name__ == "__main__":
    main()
