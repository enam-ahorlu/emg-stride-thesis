"""
src/common/stats_lib.py

The statistical helpers that used to be copied into individual scripts, gathered in one place
(refactor block 3, 7 November 2026). Each function here is one behavioural variant, copied
verbatim from the scripts that used it; copies were merged only when they were the same code
up to local variable names, docstrings and type hints. Where variants differ, the difference
is real (seeding, small-sample guards, NaN handling, return types, call conventions), and
merging them would move published numbers, so each script keeps its own variant. The scripts
import their variant under the old name (for example
`from stats_lib import bca_ci_hashseed as bca_ci`), so every old import path still works.

See docs/REFACTOR_LOG.md for which script uses which variant, and why the two bootstrap
families (fixed seed against data-hash seed) must not be merged.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import stats
from scipy.stats import norm
from scipy.stats import wilcoxon as scipy_wilcoxon

N_BOOT = 10_000   # default draws of the fixed-seed bootstrap variants (as in kc23_stats_common, window_ablation_stats)
SEED = 42         # default seed of the fixed-seed bootstrap variants


def _boot_means(rng, x, n, n_boot, max_elems=2_000_000):
    """Bootstrap means, identical to
    np.array([rng.choice(x, n, replace=True).mean() for _ in range(n_boot)]).

    Exactness (refactor block 6, 8 November 2026): a Generator draws bounded integers from one
    continuous stream (the spare half of each 64-bit word is kept in the bit generator's state, not
    in the call), so one draw of shape (k, n) gives the same indices as k draws of size n, in order;
    and the mean of each contiguous row is summed in the same order as the mean of a 1-D copy.
    Draws are made in chunks of at most max_elems values, which changes neither point. Below two
    values the original loop runs, so its edge-case behaviour is kept exactly.
    """
    if n < 2:
        return np.array([rng.choice(x, n, replace=True).mean() for _ in range(n_boot)])
    rows = max(1, max_elems // n)
    parts = [rng.choice(x, size=(min(rows, n_boot - s), n), replace=True).mean(axis=1)
             for s in range(0, n_boot, rows)]
    return np.concatenate(parts) if parts else np.array([])


# BCa CI, 95%. Seed from a hash of the data; bias-correction proportion clamped to [1e-4, 1-1e-4]; returns numpy floats; draws given as `n`.
# Was: `bca` in src/compare/compare_cnn_calibration_schedules.py; `bca` in src/compare/compare_external_validation.py; `bca` in src/stats/critique_stats.py; `bca` in src/stats/g8_resnet_se_augmentation_stats.py; `bca` in src/stats/stats_july2_experiments.py; `bca` in src/stats/stats_new_experiments.py
def bca_hashseed_np(x, n=10000):
    x = np.asarray(x, float)
    seed = int.from_bytes(hashlib.blake2b(np.ascontiguousarray(x, dtype=np.float64).tobytes(), digest_size=4).digest(), 'big')
    rng = np.random.default_rng(seed)
    th = x.mean()
    bs = _boot_means(rng, x, len(x), n)
    z0 = norm.ppf(min(max((bs < th).mean(), 1e-4), 1-1e-4))
    jk = np.array([np.delete(x, i).mean() for i in range(len(x))]); jm = jk.mean()
    den = 6*(((jm-jk)**2).sum()**1.5); a = (((jm-jk)**3).sum()/den) if den else 0
    q = lambda al: np.percentile(bs, 100*norm.cdf(z0 + (z0+norm.ppf(al))/(1-a*(z0+norm.ppf(al)))))
    return q(.025), q(.975)


# BCa CI at level 1-alpha. Fixed seed (default 42); clamp [1/n_boot, 1-1/n_boot]; quantile-based; (nan, nan) below 2 values.
# Was: `bca_ci` in src/common/kc23_stats_common.py
def bca_ci_fixedseed(diff: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05, seed: int = SEED):
    """Bias-corrected and accelerated bootstrap CI for the mean of `diff`."""
    diff = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n < 2:
        return float("nan"), float("nan")
    theta = diff.mean()
    boot = _boot_means(rng, diff, n, n_boot)
    prop = np.mean(boot < theta)
    prop = min(max(prop, 1.0 / n_boot), 1.0 - 1.0 / n_boot)
    z0 = stats.norm.ppf(prop)
    jack = np.array([np.delete(diff, i).mean() for i in range(n)])
    jbar = jack.mean()
    num = np.sum((jbar - jack) ** 3)
    den = 6.0 * (np.sum((jbar - jack) ** 2) ** 1.5)
    a_hat = num / den if den != 0 else 0.0

    def adj(z):
        return stats.norm.cdf(z0 + (z0 + z) / (1 - a_hat * (z0 + z)))

    lo = adj(stats.norm.ppf(alpha / 2))
    hi = adj(stats.norm.ppf(1 - alpha / 2))
    return float(np.quantile(boot, lo)), float(np.quantile(boot, hi))


# As bca_ci_fixedseed, but takes the array as given (no float conversion) and has no small-sample guard.
# Was: `bca_ci` in src/stats/window_ablation_stats.py
def bca_ci_fixedseed_noguard(diff: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05,
           seed: int = SEED) -> tuple[float, float]:
    """Bias-corrected and accelerated bootstrap CI for the mean of `diff`."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    theta = diff.mean()

    boot = _boot_means(rng, diff, n, n_boot)

    prop = np.mean(boot < theta)
    prop = min(max(prop, 1.0 / n_boot), 1.0 - 1.0 / n_boot)   # keep z0 finite
    z0 = stats.norm.ppf(prop)

    # jackknife acceleration
    jack = np.array([np.delete(diff, i).mean() for i in range(n)])
    jbar = jack.mean()
    num = np.sum((jbar - jack) ** 3)
    den = 6.0 * (np.sum((jbar - jack) ** 2) ** 1.5)
    a_hat = num / den if den != 0 else 0.0

    def adj(z):
        return stats.norm.cdf(z0 + (z0 + z) / (1 - a_hat * (z0 + z)))

    lo = adj(stats.norm.ppf(alpha / 2))
    hi = adj(stats.norm.ppf(1 - alpha / 2))
    return (float(np.quantile(boot, lo)), float(np.quantile(boot, hi)))


# BCa CI, 95%. Seed from a hash of the data; clamp [1e-4, 1-1e-4]; returns Python floats.
# Was: `bca_ci` in src/experiments/run_deepcoral_d1.py; `bca_ci` in src/stats/run_deepcoral_d2_analysis.py; `bca_ci` in src/stats/run_featureset_loso_analysis.py; `bca_ci` in src/experiments/run_filter_phase345.py
def bca_ci_hashseed(x, n_boot=10000):
    x = np.asarray(x, float)
    seed = int.from_bytes(hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=4).digest(), "big")
    rng = np.random.default_rng(seed)
    th = x.mean()
    bs = _boot_means(rng, x, len(x), n_boot)
    z0 = norm.ppf(min(max((bs < th).mean(), 1e-4), 1 - 1e-4))
    jk = np.array([np.delete(x, i).mean() for i in range(len(x))]); jm = jk.mean()
    den = 6 * (((jm - jk) ** 2).sum() ** 1.5)
    a = (((jm - jk) ** 3).sum() / den) if den else 0.0
    def q(al):
        z = z0 + norm.ppf(al)
        return np.percentile(bs, 100 * norm.cdf(z0 + z / (1 - a * z)))
    return float(q(.025)), float(q(.975))


# As bca_ci_hashseed, but drops NaNs first and returns (nan, nan) below 3 values.
# Was: `bca_ci` in src/experiments/run_aonly_ensemble.py; `bca_ci` in src/experiments/run_causal_smoothing.py
def bca_ci_hashseed_dropnan(x, n_boot=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3: return (np.nan, np.nan)
    seed = int.from_bytes(hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=4).digest(), "big")
    rng = np.random.default_rng(seed)
    th = x.mean()
    bs = _boot_means(rng, x, len(x), n_boot)
    z0 = norm.ppf(min(max((bs < th).mean(), 1e-4), 1 - 1e-4))
    jk = np.array([np.delete(x, i).mean() for i in range(len(x))]); jm = jk.mean()
    den = 6 * (((jm - jk) ** 2).sum() ** 1.5)
    a = (((jm - jk) ** 3).sum() / den) if den else 0.0
    def q(al):
        z = z0 + norm.ppf(al)
        return np.percentile(bs, 100 * norm.cdf(z0 + z / (1 - a * z)))
    return float(q(.025)), float(q(.975))


# Paired Cohen's dz of a - b; nan when there is no spread.
# Was: `cohen_dz` in src/experiments/run_aonly_ensemble.py
def cohen_dz(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan


# Paired Cohen's dz of a - b after dropping NaN differences; nan when there is no spread.
# Was: `cohen_dz` in src/experiments/run_causal_smoothing.py
def cohen_dz_dropnan(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    return float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan


# Paired Cohen's dz from a difference vector; nan when the differences have no spread.
# Was: `cohen_dz` in src/experiments/run_deepcoral_d1.py; `cohen_dz` in src/stats/run_deepcoral_d2_analysis.py; `cohen_dz` in src/stats/run_featureset_loso_analysis.py; `cohen_dz` in src/experiments/run_filter_phase345.py
def cohen_dz_of_diff(d):
    d = np.asarray(d, float)
    return float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan


# Paired Cohen's d of a - b; nan when there is no spread.
# Was: `d_paired` in src/stats/critique_stats.py; `cohens_d_paired` in src/experiments/run_alignment_ladder_loso.py
def cohens_d_paired_nan_if_flat(a, b):
    """Paired Cohen's d = mean(diff) / sd(diff, ddof=1)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


# Paired Cohen's d of a - b (converted to float arrays); 0.0 when there is no spread.
# Was: `cohens_d_paired` in src/common/kc23_stats_common.py
def cohens_d_paired_zero_if_flat(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, float) - np.asarray(b, float)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else 0.0


# As cohens_d_paired_zero_if_flat, but subtracts the inputs as given (arrays expected).
# Was: `cohens_d_paired` in src/stats/window_ablation_stats.py
def cohens_d_paired_zero_if_flat_raw(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else 0.0


# Paired Cohen's d of a - b with no guard for zero spread; returns a numpy float.
# Was: `d_paired` in src/compare/compare_coral_baseline.py; `d_paired` in src/compare/compare_external_validation.py; `d_paired` in src/stats/g1_ext_stats.py; `d_paired` in src/stats/g8_resnet_se_augmentation_stats.py; `d_paired` in src/stats/g9_chandrop_stats.py
def d_paired_unguarded(a, b):
    d = np.asarray(a,float)-np.asarray(b,float); return d.mean()/d.std(ddof=1)


# Holm adjustment of an array of p-values; returns an array (loop form).
# Was: `holm` in src/stats/recompute_unified_fdr_v8.py; `holm` in src/experiments/run_aonly_ensemble.py; `holm` in src/experiments/run_deepcoral_d1.py; `holm` in src/stats/run_deepcoral_d2_analysis.py; `holm` in src/stats/run_featureset_loso_analysis.py; `holm` in src/experiments/run_filter_phase345.py
def holm_array(p):
    p = np.asarray(p, float); m = len(p); out = np.empty(m); run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (m - rank) * p[i])); out[i] = run
    return out


# Holm adjustment of an array; cumulative-maximum form, capped at 1 at the end.
# Was: `holm` in src/stats/recompute_unified_fdr_v9.py
def holm_array_accumulate(p):
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * (len(p) - np.arange(len(p)))
    q = np.maximum.accumulate(q); out = np.empty(len(p)); out[o] = np.minimum(q, 1.0); return out


# Holm adjustment of an array; running maximum taken before the cap at 1.
# Was: `holm` in src/stats/d2c_analysis.py; `holm` in src/stats/d2e_analysis.py
def holm_array_cap_last(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


# Holm adjustment of an array (loop form, argument named `pvals`).
# Was: `holm` in src/experiments/run_causal_smoothing.py
def holm_array_pvals(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


# Holm adjustment of a {name: p} dict; returns a dict.
# Was: `holm` in src/stats/p1_coupling_stats.py
def holm_dict(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, p * (m - k)))
        out[name] = run
    return out


# Holm adjustment of a list of p-values; returns a list.
# Was: `holm` in src/stats/p10_ceiling_stats.py; `holm` in src/stats/p6_extension_stats.py
def holm_list(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m, run, out = len(ps), 0.0, [0.0] * len(ps)
    for k, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (m - k)))
        out[i] = run
    return out


# Holm over row dicts with configurable keys (default p_raw -> p_holm), in place.
# Was: `holm` in src/common/kc23_stats_common.py
def holm_rows(rows: list[dict], p_key: str = "p_raw", out_key: str = "p_holm") -> list[dict]:
    """Holm-Bonferroni within one family. Adds out_key, monotonic, capped at 1."""
    order = sorted(range(len(rows)), key=lambda i: rows[i][p_key])
    m = len(rows)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * rows[i][p_key])
        running = max(running, adj)
        rows[i][out_key] = running
    return rows


# Holm over row dicts: reads rows[i]['p'], writes rows[i]['p_holm'] in place.
# Was: `holm` in src/stats/g3_occlusion_stats.py
def holm_rows_p(rows: list[dict]) -> list[dict]:
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    m, run = len(rows), 0.0
    for k, i in enumerate(order):
        adj = min(1.0, rows[i]["p"] * (m - k))
        run = max(run, adj)              # enforce monotonicity
        rows[i]["p_holm"] = run
    return rows


# Holm over row dicts: reads rows[i]['p_raw'], writes rows[i]['p_holm'] in place.
# Was: `holm` in src/stats/window_ablation_stats.py
def holm_rows_p_raw(rows: list[dict]) -> list[dict]:
    """Holm-Bonferroni within a family. Adds p_holm, monotonic and capped at 1."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_raw"])
    m = len(rows)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * rows[i]["p_raw"])
        running = max(running, adj)          # enforce monotonicity
        rows[i]["p_holm"] = running
    return rows


# Holm for exactly two p-values (pa, pb).
# Was: `holm2` in src/stats/p5_subset_stats.py; `holm2` in src/stats/p6_ladder_stats.py; `holm2` in src/stats/p7_divergence_stats.py; `holm2` in src/stats/p8_informativeness_stats.py
def holm2(pa: float, pb: float) -> tuple[float, float]:
    order = sorted([("a", pa), ("b", pb)], key=lambda kv: kv[1])
    out, run = {}, 0.0
    for k, (nm, p) in enumerate(order):
        run = max(run, min(1.0, p * (2 - k)))
        out[nm] = run
    return out["a"], out["b"]


# Holm for exactly two p-values, arguments named p_primary and p_secondary.
# Was: `holm2` in src/stats/p3_external_cd_stats.py
def holm2_primary_secondary(p_primary: float, p_secondary: float) -> tuple[float, float]:
    ps = sorted([("primary", p_primary), ("secondary", p_secondary)], key=lambda kv: kv[1])
    out, run = {}, 0.0
    for k, (name, p) in enumerate(ps):
        run = max(run, min(1.0, p * (2 - k)))
        out[name] = run
    return out["primary"], out["secondary"]


# Two-sided Wilcoxon on a - b; dict with W, p rounded to 6 decimals, n_eff.
# Was: `wilcoxon_signed_rank` in src/stats/optimization_statistical_tests.py
def wilcoxon_dict(x, y):
    """Two-sided Wilcoxon signed-rank test via scipy.stats.wilcoxon. Returns dict."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    diff = a - b
    n_eff = int(np.sum(diff != 0))
    if n_eff == 0:
        return dict(W=0.0, z=float("nan"), p=1.0, n_eff=0)
    stat, p = scipy_wilcoxon(diff, alternative="two-sided")
    return dict(W=float(stat), z=float("nan"), p=round(float(p), 6), n_eff=n_eff)


# Two-sided Wilcoxon on a - b; dict with W_plus, W_minus, p rounded to 6 decimals, n_eff, mean_diff.
# Was: `wilcoxon_signed_rank` in src/stats/freq72_analysis.py
def wilcoxon_dict_wplus(x, y):
    """Two-sided Wilcoxon signed-rank test via scipy."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    diff = a - b
    n_eff = int(np.sum(diff != 0))
    mean_diff = round(float(diff.mean()), 4)
    if n_eff == 0:
        return dict(W_plus=0, W_minus=0, z=float("nan"), p=1.0, n_eff=0, mean_diff=mean_diff)
    stat, p = scipy_wilcoxon(diff, alternative="two-sided")
    W_plus = float(stat)
    W_minus = float(n_eff * (n_eff + 1) / 2.0 - W_plus)
    return dict(W_plus=W_plus, W_minus=W_minus, z=float("nan"),
                p=round(float(p), 6), n_eff=n_eff, mean_diff=mean_diff)


# Two-sided Wilcoxon on (x, y); tuple (W, W, nan, p, n_eff).
# Was: `wilcoxon_signed_rank` in src/stats/run_all_analyses.py
def wilcoxon_tuple(x, y):
    """Two-sided Wilcoxon signed-rank test using scipy.
    Returns (W_stat, W_stat, z=nan, p, n_eff) to preserve call signature."""
    d = x - y
    n_eff = int(np.sum(d != 0))  # effective n after dropping zeros
    if n_eff == 0:
        return 0.0, 0.0, float('nan'), 1.0, 0
    stat, p = scipy_wilcoxon(x, y, alternative='two-sided')
    return stat, stat, float('nan'), p, n_eff


# Wilcoxon + BCa (bca_ci_fixedseed_noguard) + Cohen's d (cohens_d_paired_zero_if_flat_raw).
# Was: `paired_test` in src/stats/window_ablation_stats.py
def paired_test_basic(a: np.ndarray, b: np.ndarray, label: str, family: str) -> dict:
    diff = a - b
    if np.allclose(diff, 0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    lo, hi = bca_ci_fixedseed_noguard(diff)
    return {
        "family": family,
        "comparison": label,
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "delta_pp": float(diff.mean() * 100),
        "p_raw": p,
        "cohens_d": cohens_d_paired_zero_if_flat_raw(a, b),
        "ci_low_pp": lo * 100, "ci_high_pp": hi * 100,
        "n": len(a),
    }


# Wilcoxon + BCa (bca_ci_fixedseed) + Cohen's dz (cohens_d_paired_zero_if_flat), with W and n_improved.
# Was: `paired_test` in src/common/kc23_stats_common.py
def paired_test_full(a: np.ndarray, b: np.ndarray, label: str = "", family: str = "") -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    if np.allclose(diff, 0):
        p = 1.0
        W = 0.0
    else:
        r = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        p, W = float(r.pvalue), float(r.statistic)
    lo, hi = bca_ci_fixedseed(diff)
    n_improved = int((diff > 0).sum())
    return {
        "family": family, "comparison": label,
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "delta_pp": float(diff.mean() * 100), "wilcoxon_W": W, "p_raw": p,
        "cohens_dz": cohens_d_paired_zero_if_flat(a, b),
        "bca_lo_pp": lo * 100, "bca_hi_pp": hi * 100,
        "n": len(a), "n_improved": n_improved,
    }


# Mean pairwise Spearman correlation for a matrix whose rows already hold ranks: np.corrcoef of the
# matrix, which is what scipy's spearmanr computes after re-ranking (a row of ranks ranks to itself).
# Was: `_corr_of_ranks` in src/stats/p2_rank_transfer_stats.py and src/stats/p8_informativeness_stats.py;
# `_mean_pairwise_corr_of_ranks` in src/stats/p9_attenuation_stats.py (written in refactor blocks 7 and 8,
# gathered here in block 10).
def mean_pairwise_corr_of_ranks(rank_mat):
    r = np.corrcoef(rank_mat)
    iu = np.triu_indices_from(r, k=1)
    return float(np.nanmean(r[iu]))
