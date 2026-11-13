#!/usr/bin/env python3
"""
src/experiments/run_cnn_norm_ablation_loso.py
==============================
Orchestrates normalization ablation for CNN LOSO.

Runs 3 new conditions (global already exists in results/cnn_loso/):
  1. none         - no scaling
  2. per_subject  - per-subject z-score before LOSO loop
  3. robust       - RobustScaler (median/IQR) per fold
The loop itself is common/run_matrix.py; this file holds the condition table and the flags.

Usage:
  python src/experiments/run_cnn_norm_ablation_loso.py [--include-global] [--npz NPZ] [--meta META]
  python src/experiments/run_cnn_norm_ablation_loso.py --conditions none,robust  # subset only
"""
import argparse
import sys

import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # restructure: src on sys.path
from common.run_matrix import ROOT, VENV_PYTHON, command, run_matrix, select

CNN_SCRIPT = ROOT / "src/train/train_cnn_loso.py"

# Default data files (raw windows NPZ, not features)
DEFAULT_NPZ = str(ROOT / "data/windows/windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR.npz")
DEFAULT_META = str(ROOT / "data/features_out" /
    "windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_meta.csv")

# Normalization conditions and output directories ("global" is the existing baseline, skipped by default)
CONDITIONS = [
    {"name": "none",        "out": "results/cnn_loso_norm_none"},
    {"name": "global",      "out": "results/cnn_loso"},
    {"name": "per_subject", "out": "results/cnn_loso_norm_persubj"},
    {"name": "robust",      "out": "results/cnn_loso_norm_robust"},
]

TEMPLATE = ["--npz", "{npz}", "--meta", "{meta}", "--out", "{out}", "--norm-mode", "{name}", "--resume", "--amp"]


def main():
    ap = argparse.ArgumentParser("CNN normalization ablation runner for LOSO")
    ap.add_argument("--include-global", action="store_true",
                    help="Also run the global condition (results/cnn_loso/). "
                         "Default: skip - global results already exist.")
    ap.add_argument("--npz", default=DEFAULT_NPZ, help="Path to raw windows NPZ file")
    ap.add_argument("--meta", default=DEFAULT_META, help="Path to meta CSV file")
    ap.add_argument("--conditions", default=None,
                    help="Comma-separated list of conditions to run (e.g. 'none,robust')")
    args = ap.parse_args()

    only = [c.strip() for c in args.conditions.split(",")] if args.conditions else None
    conditions = select(CONDITIONS, only, skip=() if args.include_global else ["global"])
    if not conditions:
        print("[ERROR] No conditions to run.")
        sys.exit(1)

    runs = [(c["name"], command(VENV_PYTHON, CNN_SCRIPT, TEMPLATE, npz=args.npz, meta=args.meta, **c),
             [f"norm={c['name']}  out={c['out']}"]) for c in conditions]
    run_matrix(runs, cwd=ROOT, strict=True,
               title=f"CNN normalization ablation: {len(conditions)} condition(s), about "
                     f"{len(conditions) * 5} to {len(conditions) * 10} hours on GPU",
               done_note=" (now run: python src/compare/compare_cnn_norm_ablation.py)")


if __name__ == "__main__":
    main()