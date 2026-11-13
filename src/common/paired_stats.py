"""
src/common/paired_stats.py

The step shared by the paired-comparison statistics scripts: subject-level vectors in, a table of
paired Wilcoxon / Cohen's d / BCa rows (optionally with a Holm and Benjamini-Hochberg family) out.
A script declares its vectors and its list of (label, a, b) tests and calls these functions; the decision
rules (which comparisons form the family, which are descriptive) stay in the script. The numerical
primitives are in common/stats_lib.py.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common.stats_lib import bca_hashseed_np, d_paired_unguarded, holm_array


def subject_vector(path, col="f1_macro", sort="subject", **filters):
    """Per-subject values of col from a CSV, rows kept by equality filters, ordered by the sort column."""
    df = pd.read_csv(path)
    for k, v in filters.items():
        df = df[df[k] == v]
    return df.sort_values(sort)[col].to_numpy(float)


def paired_row(comparison, a, b, d_fn=d_paired_unguarded, with_n=False):
    """One comparison row (a minus b): delta in percentage points, Cohen's d, raw Wilcoxon p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    w, p = wilcoxon(a, b)
    row = dict(comparison=comparison, delta_pp=round((a.mean() - b.mean()) * 100, 2),
               cohens_d=round(d_fn(a, b), 3), p=float(p))
    if with_n:
        row["n"] = len(a)
    return row


def bh_array(p):
    """Benjamini-Hochberg adjusted p-values (step-up, monotone)."""
    p = np.asarray(p, float)
    m = len(p)
    out = np.empty(m)
    prev = 1
    for r, i in enumerate(np.argsort(p)[::-1]):
        prev = min(prev, p[i] * m / (m - r))
        out[i] = prev
    return out


def family_table(tests, delta_dec=1, d_dec=2):
    """Holm and BH family over tests = [(label, a, b), ...]: comparison, delta_pp, cohens_d, p, p_holm, p_BH, sig_BH."""
    lab = [t[0] for t in tests]
    delta, d, p = [], [], []
    for _, a, b in tests:
        w, pv = wilcoxon(a, b)
        delta.append((a.mean() - b.mean()) * 100)
        d.append(d_paired_unguarded(a, b))
        p.append(pv)
    p = np.array(p)
    holm, bh = holm_array(p), bh_array(p)
    return pd.DataFrame(dict(comparison=lab, delta_pp=np.round(delta, delta_dec), cohens_d=np.round(d, d_dec),
                             p=np.round(p, 4), p_holm=np.round(holm, 4), p_BH=np.round(bh, 4),
                             sig_BH=np.where(bh < 0.05, "Yes", "No")))


def ci_table(vectors):
    """BCa 95% CI row per named vector (a dict or a list of (name, vector)): quantity, mean, ci_lo, ci_hi, n."""
    rows = []
    for name, v in (vectors.items() if isinstance(vectors, dict) else vectors):
        lo, hi = bca_hashseed_np(v)
        rows.append(dict(quantity=name, mean=round(v.mean(), 4), ci_lo=round(lo, 3), ci_hi=round(hi, 3), n=len(v)))
    return pd.DataFrame(rows)