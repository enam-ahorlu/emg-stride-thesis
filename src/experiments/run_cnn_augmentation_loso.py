# src/experiments/run_cnn_augmentation_loso.py
"""
Orchestrator: runs CNN LOSO with data augmentation across four conditions
(gaussian, chandrop, timemask, combined) using per-subject z-score
normalization. The loop is common/run_matrix.py; this file holds the condition
table and the flags. run_cnn_aug_globnorm_loso.py calls main() with the
global-normalization settings and without 'combined'.

Usage
-----
    python src/experiments/run_cnn_augmentation_loso.py
    python src/experiments/run_cnn_augmentation_loso.py --skip-conditions combined
"""
from __future__ import annotations

import argparse
import sys

import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # restructure: src on sys.path
from common.run_matrix import ROOT, VENV_PYTHON, command, run_matrix, select

# Use the project .venv which has torch+CUDA; fall back to sys.executable
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

# Fixed NPZ / meta paths
NPZ  = str(ROOT / "data/windows/windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR.npz")
META = str(ROOT / "data/windows/windows_WAK_UPS_DNS_STDUP_v1_meta_w250_ov50_conf60_AorR.csv")

# Conditions: name -> --augment value
CONDITIONS: dict[str, str] = {
    "gaussian": "gaussian",
    "chandrop": "chandrop",
    "timemask": "timemask",
    "combined": "combined",
}

TEMPLATE = ["--npz", "{npz}", "--meta", "{meta}", "--norm-mode", "{norm_mode}", "--augment", "{aug}",
            "--out", "{out}", "--resume", "--amp"]


def main(norm_mode: str = "per_subject", out_suffix: str = "", norm_label: str = "per_subject",
         done_note: str = "", conditions: dict[str, str] | None = None) -> None:
    """Run every condition. The defaults are this script's own run (per-subject normalization, four
    conditions); run_cnn_aug_globnorm_loso.py passes the global-normalization settings."""
    conditions = CONDITIONS if conditions is None else conditions
    ap = argparse.ArgumentParser(
        description=f"Orchestrate CNN LOSO with data augmentation ({norm_label} norm)."
    )
    ap.add_argument(
        "--skip-conditions",
        default="",
        help="Comma-separated list of condition names to skip "
             f"(choices: {', '.join(conditions)}). Default: empty (run all).",
    )
    args = ap.parse_args()
    skip = [c.strip() for c in args.skip_conditions.split(",") if c.strip()]

    table = [{"name": k, "aug": v} for k, v in conditions.items()]
    runs = []
    for c in select(table, skip=skip):
        out = ROOT / f"results/cnn_loso_aug_{c['name']}{out_suffix}"
        note = "" if norm_mode == "per_subject" else f"  norm={norm_mode}"
        runs.append((c["name"], command(PYTHON, ROOT / "src/train/train_cnn_loso.py", TEMPLATE, npz=NPZ, meta=META,
                                        norm_mode=norm_mode, aug=c["aug"], out=out),
                     [f"aug={c['aug']}{note}  out={out}"]))
    run_matrix(runs, done_note=f" (CNN augmentation ablation{done_note})")


if __name__ == "__main__":
    main()