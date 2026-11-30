#!/usr/bin/env python3
"""
Merge the per-experiment ablation CSVs into ablation_results.csv, the single
file plot_ablation.py reads. All rows are for n = 2048.

  ablation_warp.csv          -> full_system (warp shuffle) and shared_mem_only
  ablation_blocksize.csv     -> block_size_*
  ablation_checkinterval.csv -> check_interval_*

The log-domain vs standard-domain comparison (ablation_logdomain.csv) is not
merged: the standard-domain solver there runs on the CPU, so its timings are
not comparable with the GPU rows.
"""

import argparse
import os
import pandas as pd

N_REF = 2048


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="experiments/data")
    args = parser.parse_args()

    def load(name):
        df = pd.read_csv(os.path.join(args.data_dir, name))
        return df[df["n"] == N_REF]

    warp = load("ablation_warp.csv").copy()
    warp["config"] = warp["config"].replace({"warp_shuffle": "full_system"})

    merged = pd.concat(
        [warp, load("ablation_blocksize.csv"), load("ablation_checkinterval.csv")],
        ignore_index=True)

    out = os.path.join(args.data_dir, "ablation_results.csv")
    merged.to_csv(out, index=False)
    print(f"Merged {len(merged)} rows -> {out}")


if __name__ == "__main__":
    main()
