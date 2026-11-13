# src/experiments/run_cnn_aug_globnorm_loso.py
"""
Orchestrator: runs CNN LOSO with data augmentation across three conditions
(gaussian, chandrop, timemask) using GLOBAL z-score normalization.

This is the independent-baseline version — same augmentation experiments
but with global norm instead of per_subject, so the improvement from
augmentation can be measured independently from the normalization improvement.

No 'combined' condition — only individual augmentation strategies.

Usage
-----
    python src/experiments/run_cnn_aug_globnorm_loso.py
    python src/experiments/run_cnn_aug_globnorm_loso.py --skip-conditions timemask
"""
# Since refactor block 10 (8 November 2026) this script runs its sibling's orchestration with the
# global-normalization settings, so the two cannot drift apart. The commands it launches, the output
# folders and the messages it prints are unchanged (checked in docs/REFACTOR_LOG.md).
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # restructure: src on sys.path

from experiments.run_cnn_augmentation_loso import CONDITIONS, main

if __name__ == "__main__":
    main(norm_mode="global", out_suffix="_globnorm", norm_label="GLOBAL", done_note=" (global norm)",
         conditions={k: v for k, v in CONDITIONS.items() if k != "combined"})
