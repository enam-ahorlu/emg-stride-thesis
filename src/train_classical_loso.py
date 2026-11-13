# src/train_classical_loso.py
from __future__ import annotations

import argparse
import ast
import time
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.utils.class_weight import compute_sample_weight


# ---- helpers copied/compatible with your current conventions ----
LABEL_CANDIDATES = ["movement", "label", "status_mode", "Status", "y"]
SUBJECT_CANDIDATES = ["subject", "subject_id", "sid", "subj"]

def pick_first_existing_column(df: pd.DataFrame, candidates: List[str], what: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Could not find {what} column. Tried {candidates}. Have {list(df.columns)}")

def load_features_npz(npz_path: Path) -> np.ndarray:
    obj = np.load(npz_path, allow_pickle=False)
    # your features NPZs are typically single array; pick first key
    key = obj.files[0]
    X = obj[key]
    if X.ndim != 2:
        raise ValueError(f"Expected 2D features (N,F). Got {X.shape} from key={key}")
    return X

def encode_labels(y_str: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    uniq = sorted(set([str(v) for v in y_str]))
    label_map = {lab: i for i, lab in enumerate(uniq)}
    y_int = np.array([label_map[str(v)] for v in y_str], dtype=np.int32)
    return y_int, label_map

def save_confusion_png_csv(cm: np.ndarray, labels: List[str], out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / f"{stem}_confusion.csv")

    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(cm, interpolation="nearest")
    ax.set_title("LOSO Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}_confusion.png", dpi=160)
    plt.close(fig)

def load_best_params_lookup(reuse_dir: Path, features_stem: str, model_name: str) -> Dict[int, Dict[str, object]]:
    """Read an existing *_subjectwise.csv (from a prior GridSearchCV run) and
    return {heldout_subject: {param_name_without_clf_prefix: value}} so a
    cheap refit can reuse the already-selected hyperparameters instead of
    re-running GridSearchCV."""
    csv_path = reuse_dir / f"{features_stem}__{model_name}_nested_loso_subjectwise.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"--save-proba needs prior best_params at {csv_path}")
    df = pd.read_csv(csv_path)
    out = {}
    for _, row in df.iterrows():
        params = ast.literal_eval(row["best_params"])
        clean = {k.replace("clf__", ""): v for k, v in params.items()}
        out[int(row["heldout_subject"])] = clean
    return out


def infer_ms_per_window(model, Xte: np.ndarray, n_sample: int = 200) -> float:
    if Xte.shape[0] == 0:
        return float("nan")
    n = min(n_sample, Xte.shape[0])
    Xs = Xte[:n]
    # warmup
    _ = model.predict(Xs)
    t0 = time.perf_counter()
    _ = model.predict(Xs)
    t1 = time.perf_counter()
    return (t1 - t0) / n * 1000.0


@dataclass
class LosoRow:
    model: str
    heldout_subject: int
    n_test: int
    acc: float
    bal_acc: float
    f1_macro: float
    best_params: str
    fit_time_sec: float
    infer_ms_per_window: float
    feat_sel: str
    n_features_used: int


# ---- KC-C3.3 extended search spaces, fixed by docs/plans/EXPERIMENT_PLAN_KC23_CLASSICAL.md ----
# SVM-X (plan C3.3): "C in {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30}; gamma in {0.01, 0.1, 0.3, 1, 3, 10} x `scale`
# value (48 cells)". Corrected 26 September 2026 (docs/kc23/KC23_PREREG_CONFORMANCE.md): the first version used those six
# numbers as ABSOLUTE gammas, plus 'scale' as an extra cell (56 cells). For 72 standardized features `scale` is about
# 1/72 = 0.0139, so the plan's multiples span 1.4e-4 to 0.14 and the absolute values 0.01 to 10 sit one to three orders
# of magnitude higher: a different search. The gamma axis is now the plan's multiples OF the fitted scale value.
SVM_C_EXTENDED = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
SVM_GAMMA_MULT_EXTENDED = [0.01, 0.1, 0.3, 1, 3, 10]


def svm_gamma_scale_value(Xtr, scaler_steps) -> float:
    """sklearn's gamma='scale' value, 1 / (n_features * X.var()), on the data the SVC actually sees (after the pipeline's
    scaler, if any) for THIS outer training set."""
    Xs = Pipeline(scaler_steps).fit_transform(Xtr) if scaler_steps else Xtr
    return float(1.0 / (Xs.shape[1] * float(np.var(Xs))))


def svm_extended_grid(Xtr, scaler_steps, c_values=None, mult_values=None):
    """(param_grid, scale_value, multipliers): C x (multiplier * scale). c_values / mult_values override the plan's
    axes; that is how the plan's edge rule (extend an axis by two steps, once) is run, see kc23_c3_edge.py."""
    scale = svm_gamma_scale_value(Xtr, scaler_steps)
    cs = list(c_values) if c_values else list(SVM_C_EXTENDED)
    mults = list(mult_values) if mult_values else list(SVM_GAMMA_MULT_EXTENDED)
    return {"clf__C": cs, "clf__gamma": [float(m * scale) for m in mults]}, scale, mults


RF_GRID_EXTENDED = {
    "clf__n_estimators": [200, 500, 1000],
    "clf__max_depth": [None, 10, 20, 40],
    "clf__min_samples_leaf": [1, 2, 5, 10],
    "clf__max_features": ["sqrt", "log2", 0.25, 0.5],
}
HGB_GRID = {
    "clf__learning_rate": [0.03, 0.1, 0.3],
    "clf__max_leaf_nodes": [15, 31, 63],
    "clf__min_samples_leaf": [20, 50, 100],
    "clf__l2_regularization": [0, 1, 10],
}
KNN_GRID = {
    "clf__n_neighbors": [5, 11, 21, 41, 81],
    "clf__weights": ["uniform", "distance"],
}


def _csv_floats(text):
    return [float(x) for x in str(text).split(",") if x.strip()] if text else None


def make_search(pipe, param_grid, scoring, cv, search_mode, n_iter, seed, n_jobs):
    """KC-C3: GridSearchCV (search_mode='grid') or RandomizedSearchCV
    (search_mode='random', n_iter draws, seeded) over the same param_grid/cv/
    scoring contract used everywhere else in this file."""
    if search_mode == "random":
        return RandomizedSearchCV(pipe, param_distributions=param_grid, n_iter=n_iter,
                                  scoring=scoring, cv=cv, n_jobs=n_jobs, refit=True,
                                  random_state=seed, verbose=2)
    return GridSearchCV(pipe, param_grid=param_grid, scoring=scoring, cv=cv,
                        n_jobs=n_jobs, refit=True, verbose=2)


class ToFloat32(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X.astype(np.float32, copy=False)


def per_subject_zscore(X: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Pre-normalize each subject's features using only that subject's own
    mean/std.  This is NOT data leakage — each subject is normalized
    independently, reducing inter-subject variability while preserving
    within-subject discriminability.

    Standard approach in sEMG cross-subject literature.
    """
    X_norm = X.copy()
    for sid in np.unique(subjects):
        mask = (subjects == sid)
        Xs = X[mask]
        mu = Xs.mean(axis=0, keepdims=True)
        sd = Xs.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        X_norm[mask] = (Xs - mu) / sd
    return X_norm


def apply_feature_selection(feat_sel, n_features, Xtr, ytr, Xte, seed=42):
    """
    Fit feature selector on Xtr only, transform both Xtr and Xte.
    Returns (Xtr_sel, Xte_sel, selector_object_or_None, n_features_used).
    All fitting on training data only — no leakage.
    """
    if feat_sel == "none":
        return Xtr, Xte, None, Xtr.shape[1]

    n_feat = min(n_features, Xtr.shape[1])

    if feat_sel == "rfe":
        base_est = RandomForestClassifier(
            n_estimators=50, random_state=seed, n_jobs=4
        )
        selector = RFE(
            estimator=base_est,
            n_features_to_select=n_feat,
            step=0.1,
        )
        selector.fit(Xtr, ytr)
        Xtr_sel = selector.transform(Xtr)
        Xte_sel = selector.transform(Xte)
        n_selected = int(selector.n_features_)
        print(f"[feat_sel] RFE selected {n_selected}/{Xtr.shape[1]} features")
        return Xtr_sel, Xte_sel, selector, n_selected

    elif feat_sel == "mi":
        selector = SelectKBest(mutual_info_classif, k=n_feat)
        selector.fit(Xtr, ytr)
        Xtr_sel = selector.transform(Xtr)
        Xte_sel = selector.transform(Xte)
        n_selected = Xtr_sel.shape[1]
        scores = selector.scores_
        top_idx = np.argsort(scores)[::-1][:5]
        print(f"[feat_sel] MI selected {n_selected}/{Xtr.shape[1]} features. "
              f"Top-5 feature indices: {top_idx.tolist()}")
        return Xtr_sel, Xte_sel, selector, n_selected

    else:
        raise ValueError(f"Unknown feat_sel mode: {feat_sel}")


def main():
    ap = argparse.ArgumentParser("Leakage-proof LOSO for classical models (nested tuning).")
    ap.add_argument("--features", required=True, help="Path to features .npz (N,F)")
    ap.add_argument("--meta", required=True, help="Path to meta CSV aligned to features rows (N,...)")
    ap.add_argument("--out", default="results/loso", help="Output dir")
    ap.add_argument("--models", default="SVM,RF", help="Comma-separated subset of {SVM,RF,HGB,KNN}")
    ap.add_argument("--grid", default="default", choices=["default", "extended"],
                    help="KC-C3. default (default value) is byte-identical to the pre-KC23 "
                         "grids for SVM/RF (the inertness gate). extended uses the KC-C3.3 "
                         "search spaces (SVM: 48-cell full grid; RF: the wider random space). "
                         "HGB and KNN have no 'default' (they are new KC-C3 models), so their "
                         "grid is the KC-C3.3 space regardless of --grid.")
    ap.add_argument("--search", default="grid", choices=["grid", "random"],
                    help="KC-C3. grid (default) = GridSearchCV over the full space (SVM-X, "
                         "KNN). random = RandomizedSearchCV, --n-iter draws, seeded (RF-X, HGB).")
    ap.add_argument("--svm-c-grid", default=None,
                    help="KC-C3 edge rule only: comma list replacing the extended SVM C axis (default: the plan's "
                         "0.01..30). Used by the rerun that extends an axis by two steps, once.")
    ap.add_argument("--svm-gamma-mult-grid", default=None,
                    help="KC-C3 edge rule only: comma list replacing the extended SVM gamma multipliers of `scale` "
                         "(default: 0.01, 0.1, 0.3, 1, 3, 10).")
    ap.add_argument("--n-iter", type=int, default=30,
                    help="KC-C3. Draws for --search random (default 30, per the plan).")
    ap.add_argument("--no-scale", action="store_true", help="Disable StandardScaler (NOT recommended; kept for legacy comparison)")
    ap.add_argument("--norm-mode", default=None,
                    choices=["none", "global", "per_subject", "robust"],
                    help="Normalization ablation mode. Overrides --no-scale when set. "
                         "none=no scaling, global=StandardScaler (default), "
                         "per_subject=z-score each subject by own stats before LOSO, "
                         "robust=RobustScaler (median/IQR) in pipeline.")
    ap.add_argument("--inner-splits", type=int, default=5, help="GroupKFold splits for tuning (train subjects only)")
    ap.add_argument("--save-preds", action="store_true", help="Save y_true/y_pred aligned to full meta rows")
    ap.add_argument("--cv-scheme", default="loso", help="Tag for saved preds filenames (default: loso)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing checkpoints in --out")
    ap.add_argument("--flush-preds", action="store_true", help="Save per-subject predictions each fold (recommended for long runs)")
    ap.add_argument("--feat-sel", default="none", choices=["none", "rfe", "mi"],
                    help="Feature selection method: none=no selection, rfe=Recursive Feature Elimination "
                         "(RFE with RF base estimator), mi=Mutual Information SelectKBest")
    ap.add_argument("--n-features", type=int, default=36,
                    help="Number of features to select when --feat-sel is not 'none' (default: 36)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for RF and RFE base estimator (default: 42). "
                         "Exposed so seed-stability sweeps can vary it.")
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="Parallel workers for SVM's GridSearchCV. KEEP AT 1: deadlocks "
                         "under repeated calls in a detached process on Windows.")
    ap.add_argument("--rf-n-jobs", type=int, default=1,
                    help="Parallel workers for RandomForestClassifier's own tree-building "
                         "(within one fit). Safe to raise (e.g. 3-6) for real speed; RF's "
                         "own GridSearchCV is always sequential (n_jobs=1) regardless.")
    ap.add_argument("--save-proba", action="store_true",
                    help="Cheap refit (no GridSearchCV) reusing best_params from "
                         "--reuse-params-dir; saves predict_proba per held-out subject to "
                         "--proba-out/{MODEL}_sub{K:02d}.npz (keys: proba [n,4] in LABELS "
                         "order [DNS,STDUP,UPS,WAK], y_true [n]).")
    ap.add_argument("--proba-out", default="results/ensemble_v2/proba",
                    help="Output dir for --save-proba npz files.")
    ap.add_argument("--reuse-params-dir", default="results/loso_freq_persubj",
                    help="Dir containing prior *_nested_loso_subjectwise.csv to source "
                         "best_params from when --save-proba is set.")
    ap.add_argument("--only-heldout", default=None,
                    help="Comma list of held-out subject ids to run (e.g. '1,2,3'). "
                         "Restricts ONLY the outer LOSO iteration; normalization is still "
                         "computed over the full dataset before the loop, and CV / grid / "
                         "feature selection are unchanged. Used to shard one config across "
                         "OS processes (each writing its own --out dir), then merge. "
                         "Inert when it names all 40 subjects.")
    args = ap.parse_args()

    # Reproducibility: seed NumPy (SVM is deterministic; RF/RFE use --seed below)
    np.random.seed(args.seed)

    features_path = Path(args.features)
    meta_path = Path(args.meta)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # B1 section 1.5: provenance. Guarded, additive, RNG-inert (asserted inside).
    from common.run_config_dump import dump_run_config
    dump_run_config(out_dir, args, resolved_paths={"features": args.features, "meta": args.meta})


    X = load_features_npz(features_path).astype(np.float32, copy=False)
    meta = pd.read_csv(meta_path)

    label_col = pick_first_existing_column(meta, LABEL_CANDIDATES, "label")
    subj_col = pick_first_existing_column(meta, SUBJECT_CANDIDATES, "subject")

    y_str = meta[label_col].astype(str).to_numpy()
    subjects = meta[subj_col].astype(int).to_numpy()
    y, label_map = encode_labels(y_str)

    # ---- Resolve normalization mode ----
    # --norm-mode takes precedence over legacy --no-scale
    if args.norm_mode is not None:
        norm_mode = args.norm_mode
    elif args.no_scale:
        norm_mode = "none"
    else:
        norm_mode = "global"

    print(f"[info] norm_mode = {norm_mode}")
    print(f"[info] feat_sel = {args.feat_sel}, n_features = {args.n_features}")

    # Per-subject z-score: pre-normalize BEFORE LOSO loop (leak-free)
    if norm_mode == "per_subject":
        print("[norm] Applying per-subject z-score normalization...")
        X = per_subject_zscore(X, subjects)

    inv = {v: k for k, v in label_map.items()}
    labels_sorted = [inv[i] for i in sorted(inv.keys())]
    # LABELS order used across the ensemble-v2 pipeline; encode_labels sorts
    # alphabetically so this must equal [DNS,STDUP,UPS,WAK] under the current classes.
    LABELS = ["DNS", "STDUP", "UPS", "WAK"]
    assert labels_sorted == LABELS, f"label order mismatch: {labels_sorted} != {LABELS}"

    wanted = [m.strip().upper() for m in args.models.split(",") if m.strip()]

    best_params_lookup: Dict[str, Dict[int, Dict[str, object]]] = {}
    if args.save_proba:
        proba_out_dir = Path(args.proba_out)
        proba_out_dir.mkdir(parents=True, exist_ok=True)
        reuse_dir = Path(args.reuse_params_dir)
        for m in wanted:
            best_params_lookup[m] = load_best_params_lookup(reuse_dir, features_path.stem, m)
            print(f"[save-proba] loaded {len(best_params_lookup[m])} reused best_params for {m} from {reuse_dir}")

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt_files = {m: ckpt_dir / f"{features_path.stem}__{m}_subjectwise_ckpt.csv" for m in wanted}
    pred_fold_dir = out_dir / "predictions_folds"
    pred_fold_dir.mkdir(parents=True, exist_ok=True)
    feat_mask_dir = out_dir / "feat_masks"
    if args.feat_sel != "none":
        feat_mask_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, List[LosoRow]] = {m: [] for m in wanted}

    done_subjects = {m: set() for m in wanted}
    if args.resume:
        for m in wanted:
            fp = ckpt_dir / f"{features_path.stem}__{m}_subjectwise_ckpt.csv"
            if fp.exists():
                prev = pd.read_csv(fp)
                if "heldout_subject" in prev.columns:
                    done_subjects[m] = set(prev["heldout_subject"].astype(int).tolist())
                # also preload rows into results so final save still works
                for _, r in prev.iterrows():
                    row_dict = r.to_dict()
                    # back-fill new fields for older checkpoints that lack them
                    row_dict.setdefault("feat_sel", args.feat_sel)
                    row_dict.setdefault("n_features_used", args.n_features)
                    results[m].append(LosoRow(**row_dict))


    # full-length prediction buffers (each sample predicted once: by its heldout fold)
    y_pred_full: Dict[str, np.ndarray] = {m: np.full_like(y, fill_value=-1) for m in wanted}

    unique_subjects = sorted(np.unique(subjects).tolist())
    if args.only_heldout is not None:
        wanted_ho = {int(s) for s in args.only_heldout.split(",") if s.strip() != ""}
        unique_subjects = [s for s in unique_subjects if s in wanted_ho]
        print(f"[info] --only-heldout restricts outer LOSO to {unique_subjects}")
    print(f"[info] LOSO over {len(unique_subjects)} subjects")

    for heldout in unique_subjects:
        # Skip if ALL requested models already completed this subject
        if args.resume and all(heldout in done_subjects[m] for m in wanted):
            print(f"[resume] skipping heldout Sub{heldout:02d} (already done for all models)")
            continue

        te_mask = (subjects == heldout)
        tr_mask = ~te_mask

        Xtr_raw, ytr, gtr = X[tr_mask], y[tr_mask], subjects[tr_mask]
        Xte_raw, yte = X[te_mask], y[te_mask]

        # Inner CV for tuning: subject-group splits on TRAINING SUBJECTS only
        n_train_groups = len(np.unique(gtr))
        inner_splits = min(int(args.inner_splits), n_train_groups)
        inner_cv = GroupKFold(n_splits=inner_splits)

        for model_name in wanted:
            if args.resume and heldout in done_subjects.get(model_name, set()):
                print(f"[resume] skip {model_name} heldout Sub{heldout:02d}")
                continue

            # ---- Feature selection (fit on outer train only, no leakage) ----
            Xtr, Xte, selector, n_feat_used = apply_feature_selection(
                args.feat_sel, args.n_features, Xtr_raw, ytr, Xte_raw, seed=args.seed
            )

            # Save feature mask per fold if selection was applied
            if args.feat_sel != "none" and selector is not None:
                mask_path = feat_mask_dir / f"{features_path.stem}_{model_name}_sub{heldout:02d}_mask.npy"
                if args.feat_sel == "rfe":
                    np.save(mask_path, selector.support_)
                elif args.feat_sel == "mi":
                    np.save(mask_path, selector.get_support())
                print(f"[feat_mask] saved -> {mask_path}")

            # ---- Normalization: select scaler based on norm_mode ----
            # none           → no scaler in pipeline
            # global         → StandardScaler (train-only, leak-free)
            # per_subject    → data already pre-normalized; no pipeline scaler needed
            # robust         → RobustScaler (median/IQR, robust to outliers)

            def _build_scaler_steps():
                """Return pipeline steps for normalization."""
                if norm_mode == "global":
                    return [("scaler", StandardScaler()), ("to32", ToFloat32())]
                elif norm_mode == "robust":
                    return [("scaler", RobustScaler()), ("to32", ToFloat32())]
                else:  # none or per_subject (already pre-normalized)
                    return []

            if args.save_proba:
                # ---- Cheap refit path: reuse already-selected best_params, no GridSearchCV ----
                proba_npz = Path(args.proba_out) / f"{model_name}_sub{heldout:02d}.npz"
                if args.resume and proba_npz.exists():
                    print(f"[resume] skip save-proba {model_name} heldout Sub{heldout:02d} (npz exists)")
                    done_subjects.setdefault(model_name, set()).add(int(heldout))
                    continue

                reused = best_params_lookup[model_name][int(heldout)]
                sample_weight = None
                if model_name == "SVM":
                    steps = _build_scaler_steps()
                    steps.append(("clf", SVC(kernel="rbf", class_weight="balanced", cache_size=500,
                                              probability=True, random_state=args.seed, **reused)))
                    pipe = Pipeline(steps)
                elif model_name == "RF":
                    steps = _build_scaler_steps()
                    steps.append(("clf", RandomForestClassifier(
                        class_weight="balanced", random_state=args.seed,
                        n_jobs=args.rf_n_jobs, **reused
                    )))
                    pipe = Pipeline(steps)
                elif model_name == "HGB":
                    steps = _build_scaler_steps()
                    steps.append(("clf", HistGradientBoostingClassifier(
                        max_iter=500, early_stopping=True, validation_fraction=0.1,
                        random_state=args.seed, **reused)))
                    pipe = Pipeline(steps)
                    sample_weight = compute_sample_weight("balanced", ytr)
                elif model_name == "KNN":
                    # KC-C3.2: kNN has no class_weight equivalent -- recorded, not worked around.
                    steps = _build_scaler_steps()
                    steps.append(("clf", KNeighborsClassifier(**reused)))
                    pipe = Pipeline(steps)
                else:
                    # Found live 2026-09-24: this used to be `continue`, silently fitting
                    # nothing and letting the job exit 0 for any model this script doesn't
                    # implement (e.g. LDA, which has its own script, src/run_lda_loso.py, and
                    # must never be routed through here). A model name this script does not
                    # implement is a caller error, not a result -- raise, don't skip.
                    raise ValueError(f"src/train_classical_loso.py does not implement model "
                                     f"{model_name!r} (only SVM/RF/HGB/KNN); the caller passed "
                                     f"--models including it, which was silently no-op'd before "
                                     f"this fix. If this is LDA, use src/run_lda_loso.py instead.")

                t0 = time.perf_counter()
                if sample_weight is not None:
                    pipe.fit(Xtr, ytr, clf__sample_weight=sample_weight)
                else:
                    pipe.fit(Xtr, ytr)
                t1 = time.perf_counter()

                best = pipe
                yhat = best.predict(Xte)
                best_params_str = str({f"clf__{k}": v for k, v in reused.items()})

                proba_raw = best.predict_proba(Xte)
                clf_classes = best.named_steps["clf"].classes_.astype(int)
                proba_full = np.zeros((proba_raw.shape[0], len(LABELS)), dtype=np.float64)
                proba_full[:, clf_classes] = proba_raw  # remap to full LABELS-order columns
                np.savez(proba_npz, proba=proba_full, y_true=yte.astype(np.int32, copy=False))
                print(f"[save-proba] {model_name} Sub{heldout:02d} -> {proba_npz}")

            elif model_name == "SVM":
                steps = _build_scaler_steps()
                steps.append(("clf", SVC(kernel="rbf", class_weight="balanced", cache_size=500)))
                pipe = Pipeline(steps)

                # --grid default (the default value) is BYTE-IDENTICAL to the
                # pre-KC23 grid: {C: [1,5,10], gamma: ['scale']}, GridSearchCV,
                # n_jobs=args.n_jobs. This is the KC-C3 inertness gate.
                gamma_scale, gamma_mults = None, None
                if args.grid == "extended":
                    param_grid, gamma_scale, gamma_mults = svm_extended_grid(
                        Xtr, _build_scaler_steps(), _csv_floats(args.svm_c_grid), _csv_floats(args.svm_gamma_mult_grid))
                else:
                    param_grid = {"clf__C": [1, 5, 10], "clf__gamma": ["scale"]}

                search_mode = args.search if args.grid == "extended" else "grid"
                search = make_search(pipe, param_grid, "f1_macro",
                                     list(inner_cv.split(Xtr, ytr, groups=gtr)),
                                     search_mode, args.n_iter, args.seed,
                                     args.n_jobs)

                t0 = time.perf_counter()
                search.fit(Xtr, ytr)
                t1 = time.perf_counter()
                best = search.best_estimator_
                yhat = best.predict(Xte)
                best_params_str = str(search.best_params_)
                if gamma_scale is not None:
                    bg = float(search.best_params_["clf__gamma"])
                    pd.DataFrame([{"heldout_subject": int(heldout), "scale_value": gamma_scale,
                                   "best_gamma": bg, "best_gamma_mult": bg / gamma_scale,
                                   "c_grid": ";".join(map(str, param_grid["clf__C"])),
                                   "gamma_mult_grid": ";".join(map(str, gamma_mults))}]).to_csv(
                        out_dir / "svm_extended_gamma.csv", mode="a", header=not (out_dir / "svm_extended_gamma.csv").exists(),
                        index=False)

            elif model_name == "RF":
                steps = _build_scaler_steps()
                steps.append(("clf", RandomForestClassifier(
                    class_weight="balanced",
                    random_state=args.seed,
                    n_jobs=args.rf_n_jobs
                )))
                pipe = Pipeline(steps)

                # --grid default (the default value) is BYTE-IDENTICAL to the
                # pre-KC23 grid: {n_estimators: [200,400,500], max_depth: [None,10]},
                # GridSearchCV, n_jobs=1. This is the KC-C3 inertness gate.
                if args.grid == "extended":
                    param_grid = RF_GRID_EXTENDED
                else:
                    param_grid = {"clf__n_estimators": [200, 400, 500], "clf__max_depth": [None, 10]}

                search_mode = args.search if args.grid == "extended" else "grid"
                search = make_search(pipe, param_grid, "f1_macro",
                                     list(inner_cv.split(Xtr, ytr, groups=gtr)),
                                     search_mode, args.n_iter, args.seed, 1)

                t0 = time.perf_counter()
                search.fit(Xtr, ytr)
                t1 = time.perf_counter()
                best = search.best_estimator_
                yhat = best.predict(Xte)
                best_params_str = str(search.best_params_)

            elif model_name == "HGB":
                # KC-C3: HistGradientBoostingClassifier, new model key. max_iter=500 with
                # early stopping on an internal 10% split, per the plan. Balanced weighting
                # via sample_weight (version-independent; HGB's own class_weight support is
                # sklearn-version-gated) passed through GridSearchCV/RandomizedSearchCV's
                # fit_params, routed to the pipeline's "clf" step.
                steps = _build_scaler_steps()
                steps.append(("clf", HistGradientBoostingClassifier(
                    max_iter=500, early_stopping=True, validation_fraction=0.1,
                    random_state=args.seed)))
                pipe = Pipeline(steps)
                param_grid = HGB_GRID
                search_mode = args.search if args.search != "grid" else "random"
                # HGB is always random-search per the plan's Table C3.3 (30 draws); a
                # caller passing --search grid for HGB gets random search anyway with a
                # printed note, since a full grid here is 3x3x3x3=81 cells (not specified
                # as the intended search for HGB).
                if args.search == "grid":
                    print("[HGB] --search grid requested but HGB's space is specified as "
                          "random (30 draws) in the plan; using random search.")
                sample_weight = compute_sample_weight("balanced", ytr)
                search = make_search(pipe, param_grid, "f1_macro",
                                     list(inner_cv.split(Xtr, ytr, groups=gtr)),
                                     "random", args.n_iter, args.seed, 1)

                t0 = time.perf_counter()
                search.fit(Xtr, ytr, clf__sample_weight=sample_weight)
                t1 = time.perf_counter()
                best = search.best_estimator_
                yhat = best.predict(Xte)
                best_params_str = str(search.best_params_)

            elif model_name == "KNN":
                # KC-C3.2: kNN has no class_weight / sample_weight equivalent for
                # KNeighborsClassifier -- recorded here, not worked around.
                steps = _build_scaler_steps()
                steps.append(("clf", KNeighborsClassifier()))
                pipe = Pipeline(steps)
                param_grid = KNN_GRID
                search = make_search(pipe, param_grid, "f1_macro",
                                     list(inner_cv.split(Xtr, ytr, groups=gtr)),
                                     "grid", args.n_iter, args.seed, args.n_jobs)

                t0 = time.perf_counter()
                search.fit(Xtr, ytr)
                t1 = time.perf_counter()
                best = search.best_estimator_
                yhat = best.predict(Xte)
                best_params_str = str(search.best_params_)
            else:
                # Same fix as the --save-proba branch above: an unimplemented model name is a
                # caller error, not a silently-skipped result.
                raise ValueError(f"src/train_classical_loso.py does not implement model "
                                 f"{model_name!r} (only SVM/RF/HGB/KNN); the caller passed "
                                 f"--models including it, which was silently no-op'd before "
                                 f"this fix. If this is LDA, use src/run_lda_loso.py instead.")

            if args.flush_preds:
                # Save only this subject's predictions (safe, small, resume-friendly)
                np.save(pred_fold_dir / f"{features_path.stem}_{model_name}_sub{heldout:02d}_y_true.npy", yte.astype(np.int32, copy=False))
                np.save(pred_fold_dir / f"{features_path.stem}_{model_name}_sub{heldout:02d}_y_pred.npy", yhat.astype(np.int32, copy=False))

            # store fold predictions back into full vector
            y_pred_full[model_name][te_mask] = yhat.astype(np.int32, copy=False)

            acc = accuracy_score(yte, yhat)
            bal = balanced_accuracy_score(yte, yhat)
            f1 = f1_score(yte, yhat, average="macro", zero_division=0)

            infer_ms = infer_ms_per_window(best, Xte)

            results[model_name].append(LosoRow(
                model=model_name,
                heldout_subject=int(heldout),
                n_test=int(te_mask.sum()),
                acc=float(acc),
                bal_acc=float(bal),
                f1_macro=float(f1),
                best_params=best_params_str,
                fit_time_sec=float(t1 - t0),
                infer_ms_per_window=float(infer_ms),
                feat_sel=args.feat_sel,
                n_features_used=int(n_feat_used),
            ))

            # checkpoint append
            ckpt_path = ckpt_dir / f"{features_path.stem}__{model_name}_subjectwise_ckpt.csv"
            row_df = pd.DataFrame([results[model_name][-1].__dict__])
            if ckpt_path.exists():
                row_df.to_csv(ckpt_path, mode="a", header=False, index=False)
            else:
                row_df.to_csv(ckpt_path, index=False)

            done_subjects[model_name].add(int(heldout))

        print(f"[fold] heldout Sub{heldout:02d} done")

        # Encourage cleanup between folds (helps long runs on Windows)
        gc.collect()

    # ---- Save outputs ----
    for model_name, rows in results.items():
        df = pd.DataFrame([r.__dict__ for r in rows])
        df = df.drop_duplicates(subset=["heldout_subject"], keep="last").sort_values("heldout_subject")
        out_csv = out_dir / f"{features_path.stem}__{model_name}_nested_loso_subjectwise.csv"
        df.to_csv(out_csv, index=False)
        print(f"[save] {out_csv}")

        # Mean summary
        summary = {
            "model": model_name,
            "f1_macro_mean": float(df["f1_macro"].mean()),
            "bal_acc_mean": float(df["bal_acc"].mean()),
            "acc_mean": float(df["acc"].mean()),
            "f1_macro_sd": float(df["f1_macro"].std(ddof=1)),
            "bal_acc_sd": float(df["bal_acc"].std(ddof=1)),
        }
        pd.DataFrame([summary]).to_csv(out_dir / f"{features_path.stem}__{model_name}_nested_loso_summary.csv", index=False)

        # Global report + confusion (only buildable from predictions computed in THIS run;
        # a fully-resumed model has no fresh window-level predictions -- checkpoints only
        # store per-subject aggregate metrics, not raw predictions, unless --flush-preds
        # was used. Skip gracefully rather than crash: the summary CSV above (what
        # src/run_seed_stability.py and other callers actually consume) is already saved.)
        yhat_full = y_pred_full[model_name]
        if (yhat_full < 0).any():
            print(f"[warn] model={model_name}: no fresh predictions this run (fully resumed "
                  f"from checkpoint) -- skipping report/confusion-matrix/--save-preds for it.")
            continue
        rep = classification_report(y, yhat_full, target_names=labels_sorted, digits=4, zero_division=0)
        (out_dir / "reports").mkdir(parents=True, exist_ok=True)
        with open(out_dir / "reports" / f"{features_path.stem}__{model_name}_LOSO_report.txt", "w", encoding="utf-8") as f:
            f.write(rep)

        cm = confusion_matrix(y, yhat_full)
        save_confusion_png_csv(cm, labels_sorted, out_dir / "confusion_matrices", f"{features_path.stem}__{model_name}_LOSO")

        # Save full predictions aligned to meta (so your src/compute_per_subject_metrics.py works)
        if args.save_preds:
            pred_dir = out_dir / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            stem = features_path.stem
            scheme = args.cv_scheme
            np.save(pred_dir / f"{stem}_{model_name}_{scheme}_y_true.npy", y.astype(np.int32, copy=False))
            np.save(pred_dir / f"{stem}_{model_name}_{scheme}_y_pred.npy", yhat_full.astype(np.int32, copy=False))
            print(f"[save] preds -> {pred_dir}")

    print("DONE")


if __name__ == "__main__":
    main()
