"""
src/common/deploy_utils.py

Helpers the deployment scripts must share exactly: the file hash and the per-subject normalisation that the
serving side applies. prepare_deployment_artifacts uses these, and so did the MyoLens OOD statistics script (kept
outside the repository), so the OOD statistics could not describe a different distribution from the one the
deployed model sees.
"""
import hashlib
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ helpers --
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def per_subject_zscore_2d(X: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Feature-space transductive z-score. Mirrors train_classical_loso.py.

    One (mu, sd) pair per (subject, feature column). Population std, ddof=0.
    """
    out = X.copy().astype(np.float64)
    for sid in np.unique(subjects):
        m = subjects == sid
        block = out[m]
        mu = block.mean(axis=0, keepdims=True)
        sd = block.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        out[m] = (block - mu) / sd
    return out.astype(np.float32)
