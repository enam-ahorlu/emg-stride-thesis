# src/experiments/run_classical_featsel_loso.py
"""
Orchestrator: runs classical LOSO (SVM + RF) with feature selection across
four conditions (rfe_36, rfe_27, mi_36, mi_27) using per-subject z-score
normalization and freq-72 features. The loop is common/run_matrix.py; this file
holds the condition table and the flags. run_classical_featsel_globnorm_loso.py
calls main() with the global-normalization settings.

Usage
-----
    python src/experiments/run_classical_featsel_loso.py
    python src/experiments/run_classical_featsel_loso.py --skip-conditions rfe_27,mi_27
    python src/experiments/run_classical_featsel_loso.py --models SVM
"""
from __future__ import annotations

import argparse
import sys

import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # restructure: src on sys.path
from common.run_matrix import ROOT, command, run_matrix, select

# Fixed feature / meta paths (freq-72 extended feature set)
FEATURES = str(ROOT / "data/features_out" /
               "freq_windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_ext.npz")
META = str(ROOT / "data/features_out" /
           "freq_windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_meta.csv")

# Condition definitions: name -> (feat_sel, n_features)
CONDITIONS: dict[str, tuple[str, int]] = {
    "rfe36": ("rfe", 36),
    "rfe27": ("rfe", 27),
    "mi36":  ("mi",  36),
    "mi27":  ("mi",  27),
}

TEMPLATE = ["--features", "{features}", "--meta", "{meta}", "--out", "{out}", "--models", "{models}",
            "--norm-mode", "{norm_mode}", "--inner-splits", "5", "--feat-sel", "{feat_sel}",
            "--n-features", "{n_features}", "--resume"]


def main(norm_mode: str = "per_subject", out_suffix: str = "", norm_label: str = "per_subject",
         done_note: str = "") -> None:
    """Run every condition. The defaults are this script's own run (per-subject normalization);
    run_classical_featsel_globnorm_loso.py passes the global-normalization settings."""
    ap = argparse.ArgumentParser(
        description=f"Orchestrate classical LOSO with feature selection (freq-72, {norm_label} norm)."
    )
    ap.add_argument(
        "--skip-conditions",
        default="",
        help="Comma-separated list of condition names to skip "
             "(choices: rfe36, rfe27, mi36, mi27). Default: empty (run all).",
    )
    ap.add_argument(
        "--models",
        default="SVM,RF",
        help="Comma-separated models to pass to src/train/train_classical_loso.py (default: SVM,RF)",
    )
    args = ap.parse_args()
    skip = [c.strip() for c in args.skip_conditions.split(",") if c.strip()]

    table = [{"name": k, "feat_sel": fs, "n_features": n} for k, (fs, n) in CONDITIONS.items()]
    runs = []
    for c in select(table, skip=skip):
        out = ROOT / f"results/loso_freq_{c['name']}{out_suffix}"
        note = "" if norm_mode == "per_subject" else f"  norm={norm_mode}"
        runs.append((c["name"], command(sys.executable, ROOT / "src/train/train_classical_loso.py", TEMPLATE,
                                        features=FEATURES, meta=META, out=out, models=args.models,
                                        norm_mode=norm_mode, feat_sel=c["feat_sel"], n_features=c["n_features"]),
                     [f"feat_sel={c['feat_sel']}  n_features={c['n_features']}  models={args.models}{note}  out={out}"]))
    run_matrix(runs, done_note=f" (feature selection ablation{done_note})")


if __name__ == "__main__":
    main()