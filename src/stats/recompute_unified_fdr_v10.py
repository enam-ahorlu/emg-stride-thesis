# -*- coding: utf-8 -*-
"""v10 of the whole-thesis Benjamini-Hochberg family (29 November 2026).
v9 held 234 reported tests (231 bearing on a finding). v10 admits the subject-paired Wilcoxon contrasts of the KC23
programme that the thesis now reports with statistics, under the admission rule of Section 3.4.5. Every p-value is
recomputed here from the per-subject result files; none is copied. Multi-run arms are averaged over their training
runs per subject before the test, as the KC23 stats scripts do.
Admitted (37):
  D1 (5 runs): C1 CD gain, C2 gain jitter vs CD, C5 SE block, C6 SE x dropout, C7 skips x dropout, C9 per-subject vs
     AdaBN, C10 Deep CORAL vs AdaBN, C11 per-subject vs Deep CORAL, C12 lead over the SVM, C13 ensemble over its deep
     member, C14 400 vs 250 ms, C13b stacking vs soft vote                                                     (12)
  D2 (5 runs): occlusion R1-R2, R4-R5, R1-R3; permutation R1-R2, R4-R5, R1-R3; attenuation(0.5) R1-R2              (7)
  D3 (3 runs): per-channel offset X3 vs gain jitter R3; shared gain X4 vs none R1                                    (2)
  C2: z-scoring vs the four whitening variants at 250 and 400 ms; within-class oracle vs z-scoring at both windows  (10)
  S1 (3 runs): S-ens1 vs L0 at K = 25 and K = 10                                                                    (2)
  D5 (5 runs, ENABL3S n = 10): channel-dropout gain, gain jitter vs CD, occlusion and permutation reductions          (4)
Not admitted, by the same rule: D4 (Page trends and per-fold Spearman), C1 nested selection (bootstrap), S2 and S2b
(pooled descriptive rates), D6 (no test reported), and the noise arm X2 (reported by its level only).
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # src on sys.path
_sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "kc23" / "stats")); _sys.dont_write_bytecode = True
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(CODE, "results"); OUT = os.path.join(CODE, "figures/report_figs", "new_experiments")
def W(x): return float(wilcoxon(np.asarray(x, float)).pvalue)
rows = []
def add(fam, comp, p): rows.append(("kc23", fam, comp, p))
# ---- D1 through the repository's own loader and contrast definitions
import kc23_d1_aggregate as A
from pathlib import Path
D1_IDS = ["C1", "C2", "C5", "C6", "C7", "C9", "C10", "C11", "C12", "C13", "C14", "C13b"]
arms = [a for a in A.ARM_SPEC if a not in A.TIER_B_ARMS]
d1 = A.load_all(Path(CODE), arms)
crow, inc = A.build_contrast_rows(d1, D1_IDS)
cdf = pd.DataFrame(crow); cdf = cdf[cdf.realization.astype(str) != "published"]
for c in D1_IDS:
    per_subj = cdf[cdf.contrast == c].groupby("subject")["diff"].mean()
    assert len(per_subj) == 40, (c, len(per_subj))
    add("KC23 D1 five-run replication", "D1 %s" % c, W(per_subj))
# ---- D2
s = pd.read_csv(os.path.join(RES, "kc23_d2_reliance", "d2_persubject_sums.csv"))
m = s.groupby(["arm", "subject"])[["occlusion_sum", "permutation_sum", "attenuation_sum"]].mean()
for col, a, b in [("occlusion_sum", "R1", "R2"), ("occlusion_sum", "R4", "R5"), ("occlusion_sum", "R1", "R3"),
                  ("permutation_sum", "R1", "R2"), ("permutation_sum", "R4", "R5"), ("permutation_sum", "R1", "R3"),
                  ("attenuation_sum", "R1", "R2")]:
    add("KC23 D2 reliance measures", "D2 %s %s vs %s" % (col, a, b), W(m.loc[a][col] - m.loc[b][col]))
# ---- D3
def arm3(d):
    xs = [pd.read_csv(os.path.join(RES, "%s_s%d" % (d, sd), "cnn_arch_subjectwise.csv")).set_index("subject").f1_macro for sd in (42, 7, 123)]
    return pd.concat(xs, axis=1).mean(axis=1)
add("KC23 D3 form of perturbation", "D3 X3 offset vs R3 gain jitter", W(arm3("kc23_d3_x3") - arm3("kc23_d1_r3")))
add("KC23 D3 form of perturbation", "D3 X4 shared gain vs R1 none", W(arm3("kc23_d3_x4") - arm3("kc23_d1_r1")))
# ---- C2
def lad(w, r): return pd.read_csv(os.path.join(RES, "kc23_c2_whitening_w%d" % w, "ladder_loso_%s_SVM_subjectwise.csv" % r)).set_index("subject").f1_macro
for w in (250, 400):
    for v in ("4b", "4c", "4d", "4lw"):
        add("KC23 C2 whitening variants", "C2 w%d rung 3 vs %s" % (w, v), W(lad(w, "3") - lad(w, v)))
    add("KC23 C2 whitening variants", "C2 w%d oracle 4o vs rung 3" % w, W(lad(w, "4o") - lad(w, "3")))
# ---- S1
s1 = pd.concat([pd.read_csv(os.path.join(RES, "kc23_s1_scripted_s%d" % sd, "s1_subjectwise.csv")) for sd in (42, 7, 123)])
for K in (25, 10):
    g = s1[s1.K == K].groupby(["arm", "subject"]).f1_macro.mean()
    add("KC23 S1 scripted buffer", "S1 S-ens1 vs L0, K=%d" % K, W(g.loc["S-ens1"] - g.loc["L0"]))
# ---- D5
f5 = pd.read_csv(os.path.join(RES, "kc23_d5_stats", "d5_finding_diffs.csv"))
for fnd in ("chandrop_gain", "gainjitter_vs_chandrop", "occlusion_reduction", "permutation_reduction"):
    x = f5[f5.finding == fnd].groupby("subject")["diff"].mean(); assert len(x) == 10
    add("KC23 D5 ENABL3S replication", "D5 %s" % fnd, W(x))
NEW = rows
def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty(len(p)); out[o] = np.minimum(q, 1.0); return out
from common.stats_lib import holm_array_accumulate as holm
for name in ("A_all_reported", "B_bearing"):
    prev = pd.read_csv(os.path.join(OUT, "unified_fdr_family_v9_%s.csv" % name))
    addf = pd.DataFrame([{"group": g, "family": f, "comparison": c, "p": p, "reported": True, "bears": True} for g, f, c, p in NEW])
    df = pd.concat([prev[["group", "family", "comparison", "p", "reported", "bears"]], addf], ignore_index=True)
    df["p_BH"] = bh(df.p); df["p_holm"] = holm(df.p); df["sig"] = df.p_BH <= 0.05
    df.to_csv(os.path.join(OUT, "unified_fdr_family_v10_%s.csv" % name), index=False)
    before = prev.sig.values
    moved = int((before != df.sig.values[:len(prev)]).sum())
    print("%s: %d tests, %d survive, %d do not; existing comparisons changing side: %d"
          % (name, len(df), int(df.sig.sum()), int((~df.sig).sum()), moved))
    if name == "A_all_reported":
        for _, r in df.tail(len(NEW)).iterrows():
            print("   %-46s p=%.3g BH=%.3g %s" % (r.comparison[:46], r.p, r.p_BH, "survives" if r.sig else "does not survive"))
        chg = df.iloc[:len(prev)].assign(old=prev.p_BH.values)
        print("   largest BH shift among v9 rows: %.4g" % (chg.p_BH - chg.old).abs().max())
