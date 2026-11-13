# src/experiments/run_classical_featsel_globnorm_loso.py
"""
Orchestrator: runs classical LOSO (SVM + RF) with feature selection across
four conditions (rfe_36, rfe_27, mi_36, mi_27) using GLOBAL z-score
normalization and freq-72 features.

This is the independent-baseline version — same feature selection experiments
but with global norm instead of per_subject, so the improvement from feature
selection can be measured independently from the normalization improvement.

Usage
-----
    python src/experiments/run_classical_featsel_globnorm_loso.py
    python src/experiments/run_classical_featsel_globnorm_loso.py --skip-conditions rfe_27,mi_27
    python src/experiments/run_classical_featsel_globnorm_loso.py --models SVM
"""
# Since refactor block 10 (8 November 2026) this script runs its sibling's orchestration with the
# global-normalization settings, so the two cannot drift apart. The commands it launches, the output
# folders and the messages it prints are unchanged (checked in docs/REFACTOR_LOG.md).
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # restructure: src on sys.path

from experiments.run_classical_featsel_loso import main

if __name__ == "__main__":
    main(norm_mode="global", out_suffix="_globnorm", norm_label="GLOBAL", done_note=" (global norm)")
