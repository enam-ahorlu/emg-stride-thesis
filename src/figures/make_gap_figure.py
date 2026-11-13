#!/usr/bin/env python3
"""
src/figures/make_gap_figure.py — Results Figure 4.14 (generalization gap: baseline vs optimized).
Table 4.5 numbers, read from the result files (src/common/headline_results.py): the optimized gap is the
subject-dependent F1 minus the per-subject-normalization LOSO F1, the baseline gap is the same subject-dependent F1
minus the global-normalization LOSO F1. Printed in the thesis: 16.6/12.1/22.2 pp -> 9.7/7.0/15.1 pp, reductions 42%/42%/32%.
Output: figures/report_figs/new_experiments/generalization_gap_comparison.png
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # restructure: src on sys.path
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.headline_results import headline
OUT=Path(__file__).resolve().parents[2]/"figures/report_figs"/"new_experiments"; OUT.mkdir(parents=True,exist_ok=True)
models=["SVM","RF","CNN"]
M=["svm","rf","cnn"]
# The thesis table subtracts 3-decimal means, so round each term first to reproduce the printed gaps and reductions.
baseline=[round(round(headline(f"sd_f1_{m}")[0],3)-round(headline(f"siat_global_{m}")[0],3),3) for m in M]
optimized=[round(headline(f"gap_persubj_{m}")[0],3) for m in M]
delta=[round(b-o,3) for b,o in zip(baseline,optimized)]; red=[round((b-o)/b*100) for b,o in zip(baseline,optimized)]
x=np.arange(3); w=0.38
fig,ax=plt.subplots(figsize=(9,6))
ax.bar(x-w/2,baseline,w,label="Baseline (global norm)",color="#e8666e",edgecolor="black")
ax.bar(x+w/2,optimized,w,label="Optimized (per-subject norm)",color="#5cb85c",edgecolor="black")
for xi,v in zip(x-w/2,baseline): ax.text(xi,v+0.004,f"{v:.3f}",ha="center",fontweight="bold")
for xi,v in zip(x+w/2,optimized): ax.text(xi,v+0.004,f"{v:.3f}",ha="center",fontweight="bold")
for i in range(3):
    ax.text(x[i]+w/2,optimized[i]+0.028,f"-{delta[i]:.3f}\n({red[i]}%)",ha="center",color="#2c6fbb",fontweight="bold",fontsize=9)
ax.set_ylabel("Generalization Gap (SD F1 - LOSO F1)")
ax.set_title("Generalization Gap: Baseline vs Optimized\n(Freq-72, 40-Subject LOSO)")
ax.set_xticks(x); ax.set_xticklabels(models); ax.legend(loc="upper left"); ax.set_ylim(0,0.27); ax.grid(axis="y",alpha=0.3)
fig.tight_layout(); fig.savefig(OUT/"generalization_gap_comparison.png",dpi=150,bbox_inches="tight"); print("saved",OUT/"generalization_gap_comparison.png")
