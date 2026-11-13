# src/experiments/run_cnn_augmentation_loso.py
"""
Orchestrator: runs CNN LOSO with data augmentation across four conditions
(gaussian, chandrop, timemask, combined) using per-subject z-score
normalization.

Usage
-----
    python src/experiments/run_cnn_augmentation_loso.py
    python src/experiments/run_cnn_augmentation_loso.py --skip-conditions combined
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Use the project .venv which has torch+CUDA; fall back to sys.executable
_VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON = str(_VENV_PYTHON) if _VENV_PYTHON.exists() else sys.executable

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


def run_condition(condition_name: str, aug_value: str, skip_set: set[str],
                  norm_mode: str = "per_subject", out_suffix: str = "") -> float:
    """Launch one CNN augmentation condition. Returns wall-clock seconds elapsed."""
    if condition_name in skip_set:
        print(f"[skip] condition '{condition_name}' is in --skip-conditions list")
        return 0.0

    out_dir = ROOT / f"results/cnn_loso_aug_{condition_name}{out_suffix}"
    cmd = [
        PYTHON, str(ROOT / "src/train/train_cnn_loso.py"),
        "--npz",        NPZ,
        "--meta",       META,
        "--norm-mode",  norm_mode,
        "--augment",    aug_value,
        "--out",        str(out_dir),
        "--resume",
        "--amp",
    ]

    print(f"\n{'='*70}")
    norm_note = "" if norm_mode == "per_subject" else f"  norm={norm_mode}"
    print(f"[run] condition={condition_name}  aug={aug_value}{norm_note}")
    print(f"[run] out={out_dir}")
    print(f"[cmd] {' '.join(cmd)}")
    print(f"{'='*70}\n")

    t0 = time.perf_counter()
    result = subprocess.run(cmd, check=False)
    elapsed = time.perf_counter() - t0

    if result.returncode != 0:
        print(f"[WARN] condition '{condition_name}' exited with code {result.returncode}")
    else:
        print(f"[done] condition '{condition_name}' finished in {elapsed/60:.1f} min")

    return elapsed


def main(norm_mode: str = "per_subject", out_suffix: str = "", norm_label: str = "per_subject",
         done_note: str = "", conditions: dict[str, str] | None = None) -> None:
    """Run every condition. The defaults are this script's own run (per-subject normalization, four
    conditions); src/experiments/run_cnn_aug_globnorm_loso.py calls main() with the global-normalization settings
    and without 'combined' (merged in refactor block 10; the commands and messages of both scripts are
    unchanged)."""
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

    skip_set = {c.strip() for c in args.skip_conditions.split(",") if c.strip()}

    total_start = time.perf_counter()
    timings: dict[str, float] = {}

    for cond_name, aug_val in conditions.items():
        elapsed = run_condition(
            condition_name=cond_name,
            aug_value=aug_val,
            skip_set=skip_set,
            norm_mode=norm_mode,
            out_suffix=out_suffix,
        )
        timings[cond_name] = elapsed

    total_elapsed = time.perf_counter() - total_start
    print(f"\n{'='*70}")
    print("[summary] Per-condition timing:")
    for cond_name, secs in timings.items():
        print(f"  {cond_name:<12} {secs/60:6.1f} min")
    print(f"  {'TOTAL':<12} {total_elapsed/60:6.1f} min")
    print(f"{'='*70}")
    print(f"DONE — CNN augmentation ablation{done_note} complete.")


if __name__ == "__main__":
    main()
