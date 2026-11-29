"""src/common/headline_results.py

The headline numbers the figure scripts used to carry as typed-in lists, now read from the result files
they came from. Each entry names one file and column (a per-subject table or a summary table) and gives
the value that was typed into the figure scripts ("printed", to three decimals). Running this file checks
every entry against the printed value and exits 1 on a mismatch, so a changed result file shows up
here and not silently in a figure.

Convention: mean and SD of macro-F1 over subjects (SD with ddof=1) from the per-subject table; for the
ensembles the summary table's `f1_mean` and `f1_sd` (which uses ddof=0), as the earlier figures did.
A value passes when it is within 0.0006 of the printed one. ResNet-SE+CD is read from its summary table
(0.8395) because its exact value, 0.83949, rounds to 0.839 at three decimals while the thesis prints 0.840
(the table's four-decimal rounding was rounded again); the entry is flagged NOTE for that reason.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
FREQ = "freq_windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_ext__"
EXT = "freq_windows_ENABL3S_WAK_UPS_DNS_STDUP_w250_ov50_conf60_features_ext__"


def _sw(path, col="f1_macro"):
    return ("sw", path, col)


def _sum(path, col, sd_col):
    return ("sum", path, (col, sd_col))


def _row(path, where, mean_col, sd_col=None):
    return ("row", path, (tuple(where.items()), mean_col, sd_col))


def _ens(path, name):
    return ("ens", path, name)


# key: (source, printed mean, printed SD)
HEADLINE = {
    # SIAT-LLMD, 40-subject LOSO, per-subject normalization
    "siat_lda":          (_sw("lda_persubj/lda_subjectwise.csv"), 0.687, 0.072),
    "siat_cnn":          (_sw("cnn_loso_norm_persubj/per_subject_metrics_cnn_loso.csv"), 0.754, 0.075),
    "siat_resnet":       (_sw("cnn_loso_resnet/cnn_arch_subjectwise.csv"), 0.756, 0.071),
    "siat_rf":           (_sw(f"ensemble_v2/rf_run/{FREQ}RF_nested_loso_subjectwise.csv"), 0.773, 0.060),
    "siat_svm":          (_sw(f"ensemble_v2/svm_run/{FREQ}SVM_nested_loso_subjectwise.csv"), 0.777, 0.055),
    "siat_resnet_se":    (_sw("cnn_loso_resnet_se/cnn_arch_subjectwise.csv"), 0.782, 0.081),
    "siat_resnet_se_cd": (_sum("cnn_aug_resnet_se_chandrop/cnn_arch_summary.csv", "f1_macro_mean", "f1_macro_sd"), 0.840, 0.067),
    # ensembles (summary tables)
    "ens_svm_rf_resnet_se_soft":    (_ens("ensemble_v2/ensemble_v2_summary.csv", "SVM+RF+RESNET_SE [soft]"), 0.815, 0.062),
    "ens_svm_rf_soft":              (_ens("ensemble_v2/ensemble_v2_summary.csv", "SVM+RF [soft]"), 0.786, 0.053),
    "ens_cd_svm_rf_resnet_soft":    (_ens("ensemble_v2_aug_chandrop/ensemble_v2_summary.csv", "SVM+RF+RESNET_SE [soft]"), 0.847, 0.061),
    "ens_cd_svm_resnet_soft":       (_ens("ensemble_v2_aug_chandrop/ensemble_v2_summary.csv", "SVM+RESNET_SE [soft]"), 0.858, 0.065),
    # CNN-side adaptation on the ResNet-SE+CD backbone
    "cd_global_no_adaptation": (_sw("adabn_chandrop/adabn_subjectwise.csv", "f1_pre_adabn"), 0.787, None),
    "cd_adabn":                (_sw("adabn_chandrop/adabn_subjectwise.csv"), 0.818, 0.060),
    "cd_deep_coral":           (_sw("deep_coral_chandrop/deep_coral_subjectwise.csv"), 0.826, 0.065),
    # calibration curve of ResNet-SE+CD (K labelled windows per class), 5-draw summary
    **{f"cd_calib_k{k}": (_row("cnn_calibration_chandrop_resnet_se_multidraw/cnn_calibration_multidraw_summary.csv",
                               {"K_per_class": k}, "f1_mean", "f1_sd"), m, sd)
       for k, m, sd in [(0, 0.818, 0.069), (5, 0.830, 0.068), (10, 0.843, 0.065), (20, 0.854, 0.064)]},
    # causal (deployable) estimates, 100-window calibration
    "svm_causal_calib100": (_row("loso_freq_streaming/streaming_buffer_rescore_summary.csv", {"config": "calib100", "model": "SVM"}, "f1_incl"), 0.745, None),
    "cd_causal_calib100":  (_row("adabn_causal_chandrop/adabn_causal_summary.csv", {"config": "calib100"}, "f1_mean"), 0.768, None),
    # augmentation on ResNet-SE (channel dropout is siat_resnet_se_cd)
    "aug_none":     (_sw("cnn_aug_resnet_se_none/cnn_arch_subjectwise.csv"), 0.782, None),
    "aug_gaussian": (_sw("cnn_aug_resnet_se_gaussian/cnn_arch_subjectwise.csv"), 0.778, None),
    "aug_timemask": (_sw("cnn_aug_resnet_se_timemask/cnn_arch_subjectwise.csv"), 0.781, None),
    "aug_combined": (_sw("cnn_aug_resnet_se_combined/cnn_arch_subjectwise.csv"), 0.833, None),
    # hard-vote ensemble step of the optimization journey: the first ensemble run (run_ensemble_loso, Table A.8), not the
    # regenerated v2 run (0.795, Table A.9); the thesis prints both and says they are different runs of the same vote
    "ens_hard_svm_rf_cnn": (_row("../figures/report_figs/ensemble_summary.csv", {"ensemble": "SVM+RF+CNN"}, "f1_mean", "f1_sd"), 0.792, None),
    # subject-dependent F1 and the per-subject-normalization gap, Freq-72 40-subject LOSO (Table 4.5 inputs)
    **{f"sd_f1_{m}": (_row("../figures/report_figs/freq72_generalization_gap_summary.csv", {"model": name}, "f1_sd_mean"), v, None)
       for m, name, v in [("svm", "SVM", 0.874), ("rf", "RF", 0.843), ("cnn", "CNN", 0.904)]},
    **{f"gap_persubj_{m}": (_row("../figures/report_figs/freq72_generalization_gap_summary.csv", {"model": name}, "delta_f1_mean"), v, None)
       for m, name, v in [("svm", "SVM", 0.097), ("rf", "RF", 0.070), ("cnn", "CNN", 0.151)]},
    # normalization replication, global vs per-subject
    "siat_global_svm":       (_sw(f"loso_freq/{FREQ}SVM_nested_loso_subjectwise.csv"), 0.708, None),
    "siat_global_rf":        (_sw(f"loso_freq/{FREQ}RF_nested_loso_subjectwise.csv"), 0.722, None),
    "siat_global_cnn":       (_sw("cnn_loso/per_subject_metrics_cnn_loso.csv"), 0.682, None),
    "siat_global_resnet_se": (_sw("adabn_cnn_resnet_se/adabn_subjectwise.csv", "f1_pre_adabn"), 0.703, None),
    "enabl3s_global_svm":       (_sw(f"ext_global/{EXT}SVM_nested_loso_subjectwise.csv"), 0.554, None),
    "enabl3s_global_rf":        (_sw(f"ext_global/{EXT}RF_nested_loso_subjectwise.csv"), 0.525, None),
    "enabl3s_global_cnn":       (_sw("ext_cnn_global/per_subject_metrics_cnn_loso.csv"), 0.387, None),
    "enabl3s_global_resnet_se": (_sw("ext_resnet_se_global/cnn_arch_subjectwise.csv"), 0.476, None),
    "enabl3s_persubj_svm":       (_sw(f"ext_persubj/{EXT}SVM_nested_loso_subjectwise.csv"), 0.657, None),
    "enabl3s_persubj_rf":        (_sw(f"ext_persubj/{EXT}RF_nested_loso_subjectwise.csv"), 0.636, None),
    "enabl3s_persubj_cnn":       (_sw("ext_cnn_persubj/per_subject_metrics_cnn_loso.csv"), 0.556, None),
    "enabl3s_persubj_resnet_se": (_sw("ext_resnet_se_persubj/cnn_arch_subjectwise.csv"), 0.565, None),
    "enabl3s_persubj_resnet_se_cd": (_sw("ext_chandrop_resnet_se_persubj/cnn_arch_subjectwise.csv"), 0.637, None),
    "enabl3s_global_resnet_se_cd":  (_sw("ext_chandrop_resnet_se_global/cnn_arch_subjectwise.csv"), 0.504, None),
    "enabl3s_ens_cd": (_ens("ext_ensemble_v2_chandrop/ensemble_v2_summary.csv", "SVM+RESNET_SE [soft]"), 0.706, None),
}


def headline(key):
    """(mean, sd) for one headline number, computed from its result file. sd is None where no SD is plotted."""
    (kind, rel, col), _, sd_printed = HEADLINE[key]
    d = pd.read_csv(R / rel)
    if kind == "sw":
        v = d[col].to_numpy(float)
        return float(v.mean()), (float(v.std(ddof=1)) if sd_printed is not None else None)
    if kind == "row":
        where, mcol, scol = col
        sel = d
        for k, v in where:
            sel = sel[sel[k] == v]
        return float(sel[mcol].iloc[0]), (float(sel[scol].iloc[0]) if scol else None)
    if kind == "sum":
        return float(d[col[0]].iloc[0]), float(d[col[1]].iloc[0])
    row = d[d["ensemble"] == col].iloc[0]
    return float(row["f1_mean"]), float(row["f1_sd"])


# Printed numbers known to disagree with the current result files; reported as STALE, not as failures, until the thesis text is checked.
KNOWN_STALE = set()  # none at present


def verify():
    bad = 0
    for k, (_, m, s) in HEADLINE.items():
        mean, sd = headline(k)
        ok = abs(mean - m) < 0.0006 and (s is None or abs(sd - s) < 0.0006)
        note = ok and round(mean, 3) != m
        stale = (not ok) and k in KNOWN_STALE
        bad += (not ok) and not stale
        print(f"{'NOTE' if note else ('ok ' if ok else ('STALE' if stale else 'BAD'))} {k:28s} {mean:.4f} {'' if sd is None else f'{sd:.4f}'}  printed {m} {'' if s is None else s}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if verify() else 0)
