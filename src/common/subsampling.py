"""
src/common/subsampling.py

Subject-stratified subsampling used by the class-conditional probe ladders.
"""
import numpy as np


def size_matched_subsample(subjects, n_total, seed):
    """Stratified-by-subject subsample of n_total rows total (>= base per
    subject so StratifiedKFold(5) on `subjects` stays valid), drawn from ALL
    classes -- the class-pooled control at the class-conditional probe's own
    window budget."""
    rng = np.random.default_rng(seed)
    subs_u = np.unique(subjects)
    n_subj = len(subs_u)
    base = n_total // n_subj
    rem = n_total - base * n_subj
    order = rng.permutation(subs_u)
    idx_out = []
    for i, s in enumerate(order):
        take = base + (1 if i < rem else 0)
        pool = np.where(subjects == s)[0]
        take = min(take, len(pool))
        if take > 0:
            idx_out.append(rng.choice(pool, take, replace=False))
    return np.concatenate(idx_out)
