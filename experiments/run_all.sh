#!/bin/bash
# ============================================================================
# run_all.sh — Master script to run all experiments and generate figures
# ============================================================================
#
# Prerequisites:
#   1. Build the project: mkdir build && cd build && cmake .. && make -j
#   2. Install Python deps: pip install numpy pandas matplotlib seaborn pot geomloss torch
#
# Usage:
#   cd Fast-Sinkhorn-CUDA
#   bash experiments/run_all.sh [build_dir]
#
# ============================================================================

set -e

BUILD_DIR="${1:-build}"
DATA_DIR="experiments/data"
PAPER_DIR="paper"

echo "============================================"
echo "  Fast-Sinkhorn-CUDA: Full Experiment Suite"
echo "============================================"
echo ""

mkdir -p "$DATA_DIR"

# Record environment info
echo "=== Environment ===" | tee "$DATA_DIR/environment.txt"
date | tee -a "$DATA_DIR/environment.txt"
nvidia-smi | tee -a "$DATA_DIR/environment.txt"
nvcc --version | tee -a "$DATA_DIR/environment.txt"
echo "" | tee -a "$DATA_DIR/environment.txt"

# ============================================================================
# 1. Baseline comparisons
# ============================================================================
echo ""
echo "[1/8] Running baseline: ours (C++)"
"$BUILD_DIR/bench_ours"

echo ""
echo "[2/8] Running baseline: POT (CPU)"
python experiments/baselines/bench_pot.py --output-dir "$DATA_DIR"

echo ""
echo "[3/8] Running baseline: GeomLoss (GPU)"
python experiments/baselines/bench_geomloss.py --output-dir "$DATA_DIR" || echo "  (GeomLoss not installed, skipping)"

echo ""
echo "[4/8] Running baseline: PyTorch Sinkhorn (GPU)"
python experiments/baselines/bench_pytorch_sinkhorn.py --output-dir "$DATA_DIR" || echo "  (PyTorch not available, skipping)"

# ============================================================================
# 2. Scaling experiment
# ============================================================================
echo ""
echo "[5/8] Running scaling experiment"
"$BUILD_DIR/scaling_experiment"

# ============================================================================
# 3. Ablation studies
# ============================================================================
echo ""
echo "[6/8] Running ablation studies"
"$BUILD_DIR/ablation_warp_shuffle"
"$BUILD_DIR/ablation_log_domain"
"$BUILD_DIR/ablation_block_size"
"$BUILD_DIR/ablation_check_interval"

# Merge the ablation CSVs into ablation_results.csv
python experiments/ablation/merge_ablation.py --data-dir "$DATA_DIR"

# ============================================================================
# 4. Stability experiment
# ============================================================================
echo ""
echo "[7/8] Running stability experiment"
"$BUILD_DIR/stability_epsilon"

# ============================================================================
# 5. Convergence experiment
# ============================================================================
echo ""
echo "[8/8] Running convergence experiment"
"$BUILD_DIR/convergence_profile"

# ============================================================================
# 6. Generate all figures
# ============================================================================
echo ""
echo "=== Generating figures ==="
python experiments/baselines/plot_baselines.py --data-dir "$DATA_DIR" --output-dir "$PAPER_DIR"
python experiments/scaling/plot_scaling.py --data-dir "$DATA_DIR" --output-dir "$PAPER_DIR"
python experiments/ablation/plot_ablation.py --data-dir "$DATA_DIR" --output-dir "$PAPER_DIR"
python experiments/stability/plot_stability.py --data-dir "$DATA_DIR" --output-dir "$PAPER_DIR"
python experiments/convergence/plot_convergence.py --data-dir "$DATA_DIR" --output-dir "$PAPER_DIR"

echo ""
echo "============================================"
echo "  All experiments complete!"
echo "  Data:    $DATA_DIR/"
echo "  Figures: $PAPER_DIR/figures/"
echo "  Tables:  $PAPER_DIR/tables/"
echo "============================================"
