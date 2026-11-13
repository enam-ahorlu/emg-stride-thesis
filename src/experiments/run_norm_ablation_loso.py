#!/usr/bin/env python3
"""
src/experiments/run_norm_ablation_loso.py
=========================
Orchestrates normalization ablation for LOSO classical models.

Runs 4 conditions:
  1. none         - no scaling at all
  2. global       - StandardScaler (current default, results already exist)
  3. per_subject  - per-subject z-score before LOSO loop
  4. robust       - RobustScaler (median/IQR) in pipeline

Each condition runs SVM then RF separately (stop-start memory management).
The loop itself is common/run_matrix.py; this file holds the condition table and the flags.

Usage:
  python src/experiments/run_norm_ablation_loso.py [--skip-global] [--features FEATURES] [--meta META]
"""
import argparse

import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # restructure: src on sys.path
from common.run_matrix import ROOT, VENV_PYTHON, command, run_matrix, select

LOSO_SCRIPT = ROOT / "src/train/train_classical_loso.py"

# Default feature files (base-36)
DEFAULT_FEATURES = str(ROOT / "data/features_out" /
    "windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_base.npz")
DEFAULT_META = str(ROOT / "data/features_out" /
    "windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_meta.csv")

# Normalization conditions and output directories ("global" reuses results/loso_light)
CONDITIONS = [
    {"name": "none",        "out": "results/loso_norm_none"},
    {"name": "global",      "out": "results/loso_light"},
    {"name": "per_subject", "out": "results/loso_norm_persubj"},
    {"name": "robust",      "out": "results/loso_norm_robust"},
]

TEMPLATE = ["--features", "{features}", "--meta", "{meta}", "--out", "{out}", "--models", "{model}",
            "--norm-mode", "{name}", "--inner-splits", "5", "--save-preds", "--cv-scheme", "loso",
            "--resume", "--flush-preds"]


def main():
    ap = argparse.ArgumentParser("Normalization ablation runner for LOSO")
    ap.add_argument("--skip-global", action="store_true",
                    help="Skip global condition (results already in results/loso_light/)")
    ap.add_argument("--features", default=DEFAULT_FEATURES)
    ap.add_argument("--meta", default=DEFAULT_META)
    ap.add_argument("--conditions", default=None,
                    help="Comma-separated list of conditions to run (e.g. 'none,per_subject')")
    ap.add_argument("--models", default="SVM,RF",
                    help="Comma-separated models to run")
    args = ap.parse_args()

    models = [m.strip().upper() for m in args.models.split(",")]
    only = [c.strip() for c in args.conditions.split(",")] if args.conditions else None
    conditions = select(CONDITIONS, only, skip=["global"] if args.skip_global else ())

    runs = [(f"{c['name']}/{m}", command(VENV_PYTHON, LOSO_SCRIPT, TEMPLATE, features=args.features,
                                         meta=args.meta, model=m, **c),
             [f"norm={c['name']}  model={m}  out={c['out']}"])
            for c in conditions for m in models]
    run_matrix(runs, cwd=ROOT, strict=True,
               title=f"Normalization ablation: {len(conditions)} conditions x {len(models)} models",
               done_note=" (now run: python src/compare/compare_norm_ablation.py)")


if __name__ == "__main__":
    main()