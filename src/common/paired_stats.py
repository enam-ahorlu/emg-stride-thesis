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

# ---- arm loaders and CI rows shared by the pre-registered p*/w*/g*/d2* scripts (refactor block R11) ----
import sys
from pathlib import Path

from scipy import stats as _sp_stats
from scipy.stats import bootstrap

from common.stats_lib import bca_ci_fixedseed_noguard, cohens_d_paired_zero_if_flat_raw

REPO = Path(__file__).resolve().parents[2]


def load_subjectwise_f1(dirname, hint="", dupes=True, expect_n=None, n_policy="exit", dropna=True, named=True,
                        indent=""):
    """f1_macro per subject (index = subject, sorted) from <dirname>/cnn_arch_subjectwise.csv.

    Exits if the file is missing (hint is appended to the message) or, when dupes, if a subject appears twice (a
    --resume double-appended). With expect_n, a count other than expect_n exits (n_policy="exit", counted on
    distinct subjects) or prints a warning (n_policy="warn", counted on rows). dropna drops incomplete rows;
    named names the series after dirname."""
    p = REPO / dirname / "cnn_arch_subjectwise.csv"
    if not p.exists():
        sys.exit(f"missing {p}{hint}")
    df = pd.read_csv(p)
    sc = "subject" if "subject" in df.columns else "heldout_subject"
    df = df[[sc, "f1_macro"]].rename(columns={sc: "subject"})
    if dropna:
        df = df.dropna()
    if dupes and df["subject"].duplicated().any():
        sys.exit(f"{p} has duplicated subjects; a --resume double-appended")
    if expect_n is not None:
        if n_policy == "exit" and df["subject"].nunique() != expect_n:
            sys.exit(f"{p} has {df['subject'].nunique()} subjects, expected {expect_n}")
        if n_policy == "warn" and len(df) != expect_n:
            print(f"{indent}WARNING: {dirname} has {len(df)} subjects, expected {expect_n}", file=sys.stderr)
    s = df.set_index("subject")["f1_macro"].sort_index()
    return s.rename(dirname) if named else s


def load_deep_coral_arm(d):
    """Deep CORAL arm directory d: f1_macro merged with the alignment metrics, one row per subject, 40 required."""
    d = Path(d)
    f = pd.read_csv(d / "deep_coral_subjectwise.csv").drop_duplicates("subject", keep="last")
    a = pd.read_csv(d / "alignment_subjectwise.csv").drop_duplicates("subject", keep="last")
    m = f[["subject", "f1_macro"]].merge(a, on="subject")
    if len(m) != 40:
        raise SystemExit(f"{d}: {len(m)} complete folds, expected 40. Report the arm as unfinished.")
    return m.sort_values("subject").reset_index(drop=True)


def paired_bca(a, b, name, scale=100.0):
    """b minus a, in pp for probe/F1-like metrics (scale=100) or raw units (scale=1): means, delta, dz, BCa CI, p."""
    d = (b - a) * scale
    p = wilcoxon(b, a).pvalue if np.any(d != 0) else 1.0
    ci = bootstrap((d,), np.mean, method="BCa", n_resamples=10000, random_state=42).confidence_interval
    return {"metric": name, "mean_a": a.mean(), "mean_b": b.mean(), "delta": d.mean(),
            "dz": d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan,
            "bca_lo": ci.low, "bca_hi": ci.high, "n_b_lower": int((d < 0).sum()), "p": p}


def _ci_row(label, d, p, dz, n):
    lo, hi = bca_ci_fixedseed_noguard(d)
    return {"comparison": label, "delta_pp": float(d.mean() * 100), "p_raw": p, "cohens_d": dz,
            "ci_low_pp": lo * 100, "ci_high_pp": hi * 100, "n": n}


def paired_ci_row(a, b, label):
    """a minus b: delta pp, Wilcoxon p (1.0 when identical), Cohen's d, BCa CI of the difference, n."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    p = 1.0 if np.allclose(d, 0) else float(_sp_stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    return _ci_row(label, d, p, cohens_d_paired_zero_if_flat_raw(a, b), len(a))


def one_sample_ci_row(vec, label):
    """Same row for one vector tested against zero."""
    p = 1.0 if np.allclose(vec, 0) else float(_sp_stats.wilcoxon(vec, zero_method="wilcox", alternative="two-sided").pvalue)
    sd = vec.std(ddof=1)
    return _ci_row(label, vec, p, float(vec.mean() / sd) if sd > 0 else 0.0, len(vec))
