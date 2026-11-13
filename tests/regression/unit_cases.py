"""
Function-level regression cases.

Each group calls the shared functions that the refactor is most likely to move, merge or
speed up, on fixed inputs, and returns a flat {name: array} dict. run_regression.py runs
each group in its own subprocess (so memory is released and import side effects stay
contained), saves the dict as .npz, and compares it with the golden capture.

The names called here are part of the refactor's interface: if a function moves, its
old import path must keep working, or this file is updated in the same commit with the
mapping recorded in docs/REFACTOR_LOG.md.

Usage (normally via run_regression.py):
    python tests/regression/unit_cases.py --group features --out x.npz --data-root C:\\dev\\emg-stride-thesis
"""
from __future__ import annotations

import argparse
import ast
import re
import inspect
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))

WIN_STEM = "windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR"
WIN_META = REPO / "data/windows" / "windows_WAK_UPS_DNS_STDUP_v1_meta_w250_ov50_conf60_AorR.csv"
FEAT72 = REPO / "data/features_out" / f"freq_{WIN_STEM}_features_ext.npz"
FEAT72_META = REPO / "data/features_out" / f"freq_{WIN_STEM}_features_meta.csv"
FIXTURE_SUBJECTS = (1, 2)
FIXTURE_PER_CLASS = 32
SCRATCH = REPO / "_regress"


# ---------------------------------------------------------------- helpers

def _flatten(prefix, value, out):
    """Turn nested results (tuples, dicts, frames, tensors) into named arrays."""
    try:
        import torch
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
    except ImportError:
        pass
    try:
        import pandas as pd
        if isinstance(value, pd.DataFrame):
            for c in value.columns:
                col = value[c].to_numpy()
                out[f"{prefix}.{c}"] = col.astype(str) if col.dtype == object else col
            return
        if isinstance(value, pd.Series):
            v = value.to_numpy()
            out[prefix] = v.astype(str) if v.dtype == object else v
            return
    except ImportError:
        pass
    if isinstance(value, dict):
        for k in sorted(value, key=str):
            _flatten(f"{prefix}.{k}", value[k], out)
    elif isinstance(value, (list, tuple)) and value and not all(isinstance(v, (int, float, np.number, str, type(None))) for v in value):
        for i, v in enumerate(value):
            _flatten(f"{prefix}[{i}]", v, out)
    elif value is None:
        out[prefix] = np.array("None")
    elif isinstance(value, (str, bytes)):
        out[prefix] = np.array(str(value))
    else:
        arr = np.asarray(value)
        if arr.dtype == object:
            arr = np.array([str(v) for v in np.ravel(arr)])
        out[prefix] = arr


def load_functions(path: Path, names: set[str]) -> dict:
    """Execute only a file's imports, literal constants and function/class definitions, so
    helpers can be taken from scripts that run their work at import time (no __main__ guard)."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    siblings = {p.stem for p in SRC.rglob("*.py") if p.name != "__init__.py"}
    siblings |= {p.name for p in SRC.iterdir() if p.is_dir() and (p / "__init__.py").exists()}   # role folders (restructure)
    ns = {"__name__": "_regress_" + path.stem, "__file__": str(path)}
    for node in tree.body:
        keep = False
        if isinstance(node, ast.Import):
            keep = all(a.name.split(".")[0] not in siblings for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            # stats_lib is a pure library (refactor block 3): its imports are safe to execute
            keep = node.level == 0 and (mod not in siblings or (node.module or "").split(".")[-1] == "stats_lib")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            keep = not any(isinstance(n, ast.Call) for n in ast.walk(node))
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            keep = True
        if keep:
            try:
                exec(compile(ast.Module([node], []), str(path), "exec"), ns)
            except Exception:
                pass
    return {k: ns[k] for k in names if k in ns and callable(ns[k])}


def fixture_windows(data_root: Path):
    """X_raw and X_env for FIXTURE_PER_CLASS windows per class of FIXTURE_SUBJECTS, streamed out
    of the compressed archive row by row so the 450 MB array is never held in memory.
    Cached in _regress/fixture_windows.npz (gitignored, derived from the raw dataset)."""
    import pandas as pd
    cache = SCRATCH / "fixture_windows.npz"
    meta = pd.read_csv(WIN_META)
    want = []
    for s in FIXTURE_SUBJECTS:
        for mv in sorted(meta["movement"].astype(str).unique()):
            idx = np.flatnonzero((meta["subject"].to_numpy() == s) & (meta["movement"].astype(str).to_numpy() == mv))
            want.extend(idx[:FIXTURE_PER_CLASS].tolist())
    want = np.array(sorted(want))
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["index"], want):
            return z["X_raw"], z["X_env"], meta.iloc[want].reset_index(drop=True)
    import numpy.lib.format as F
    out = {}
    with zipfile.ZipFile(data_root / "data/windows" / f"{WIN_STEM}.npz") as zf:
        for key in ("X_raw", "X_env"):
            with zf.open(f"{key}.npy") as f:
                version = F.read_magic(f)
                shape, fortran, dtype = (F.read_array_header_1_0 if version == (1, 0) else F.read_array_header_2_0)(f)
                assert not fortran and shape[0] == len(meta), (shape, len(meta))
                rowbytes = int(np.prod(shape[1:])) * dtype.itemsize
                rows, pos, wi = [], 0, 0
                while wi < len(want):
                    target = int(want[wi])
                    if target > pos:
                        skip = (target - pos) * rowbytes
                        while skip:
                            chunk = f.read(min(skip, 1 << 24)); skip -= len(chunk)
                        pos = target
                    rows.append(np.frombuffer(f.read(rowbytes), dtype=dtype).reshape(shape[1:]).copy())
                    pos += 1; wi += 1
                out[key] = np.stack(rows)
    SCRATCH.mkdir(exist_ok=True)
    np.savez(cache, index=want, **out)
    return out["X_raw"], out["X_env"], meta.iloc[want].reset_index(drop=True)


def real_f1_pair():
    """Per-subject SVM macro-F1, per-subject norm against global norm (n = 40): realistic paired data."""
    import pandas as pd
    a = pd.read_csv(REPO / f"results/loso_freq_persubj/freq_{WIN_STEM}_features_ext__SVM_nested_loso_subjectwise.csv")
    b = pd.read_csv(REPO / f"results/loso_freq/freq_{WIN_STEM}_features_ext__SVM_nested_loso_subjectwise.csv")
    a = a.sort_values("heldout_subject").f1_macro.to_numpy(float)
    b = b.sort_values("heldout_subject").f1_macro.to_numpy(float)
    return a, b


# ---------------------------------------------------------------- groups

def group_features(data_root):
    import data.extract_features as ef
    X_raw, _, _ = fixture_windows(data_root)
    X = X_raw                                                    # stored as (N, C, T)
    if X.shape[1] > X.shape[2]:                                  # extract_features.main's own orientation rule
        X = np.ascontiguousarray(X.transpose(0, 2, 1))
    out = {}
    singles = {
        "mav": lambda x: ef.feat_mav(x), "rms": lambda x: ef.feat_rms(x), "wl": lambda x: ef.feat_wl(x),
        "zc": lambda x: ef.feat_zc(x, thr=1e-6), "wamp": lambda x: ef.feat_wamp(x, thr=1e-6),
        "entropy": lambda x: ef.feat_entropy_shannon(x, n_bins=32),
        "mnf2000": lambda x: ef.feat_mean_freq(x, fs=2000.0), "mdf2000": lambda x: ef.feat_median_freq(x, fs=2000.0),
        "sp2000": lambda x: ef.feat_spectral_power(x, fs=2000.0),
        "mnf1920": lambda x: ef.feat_mean_freq(x, fs=1920.0), "mdf1920": lambda x: ef.feat_median_freq(x, fs=1920.0),
        "wavelet": lambda x: ef.feat_wavelet_energy(x, wavelet="db4", level=2),
    }
    for name, fn in singles.items():
        out[f"feat.{name}"] = np.stack([fn(X[i]) for i in range(len(X))])
    configs = {
        "freq72": ef.FeatureConfig(use_wavelet=False, use_freq=True, sampling_rate=2000.0),
        "freq72_fs1920": ef.FeatureConfig(use_wavelet=False, use_freq=True, sampling_rate=1920.0),
        "ext_default": ef.FeatureConfig(),
        "all_on": ef.FeatureConfig(use_entropy=True, use_freq=True),
    }
    for name, cfg in configs.items():
        base, ext = ef.extract_features(X, cfg)
        out[f"extract.{name}.base"], out[f"extract.{name}.ext"] = base, ext
    return out


def _synthetic_trial(seed=7, n=1920 * 6, fs=1920.0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    df = pd.DataFrame({"Time": t})
    for c in range(9):
        df[f"sEMG{c + 1}"] = (rng.standard_normal(n) * 1e-4 * (1 + 0.5 * np.sin(2 * np.pi * (0.5 + 0.1 * c) * t))).astype(np.float64)
    status = np.empty(n, dtype=object)
    edges = np.linspace(0, n, 9).astype(int)
    labels = ["A", "R", "A", "0", 1.0, "A", np.nan, "R"]
    for k in range(8):
        status[edges[k]:edges[k + 1]] = labels[k]
    df["Status"] = status
    return df, fs


def group_preprocess(data_root):
    import pandas as pd
    import data.preprocess_emg as pp
    out = {}
    for fs in (1920.0, 2000.0, 1000.0):
        b, a = pp.design_bandpass(fs, 20.0, 450.0, 4)
        out[f"bandpass.{int(fs)}.b"], out[f"bandpass.{int(fs)}.a"] = b, a
    df, fs = _synthetic_trial()
    emg = pp.get_emg_cols(df)
    out["est_fs"] = np.array(pp.estimate_fs(df["Time"].to_numpy()))
    for causal in (False, True):
        cfg = pp.PreprocessConfig(base_dir=Path("."), win_ms=250.0, overlap=0.5, min_label_conf=0.6,
                                  causal_bandpass=causal, causal_envelope=causal)
        filt = pp.apply_bandpass(df, fs, cfg)
        env = pp.rectify_and_envelope(filt, fs, cfg)
        tag = "causal" if causal else "zerophase"
        out[f"{tag}.filt"] = filt[emg].to_numpy()
        out[f"{tag}.env"] = env[emg].to_numpy()
        for mv, active_stdup in (("WAK", False), ("STDUP", False), ("STDUP", True), ("UPS", False)):
            cfg2 = pp.PreprocessConfig(base_dir=Path("."), win_ms=250.0, overlap=0.5, min_label_conf=0.6,
                                       causal_bandpass=causal, causal_envelope=causal,
                                       keep_only_active_stdup=active_stdup)
            Xr, Xe, rows = pp.window_trial(filt, env, fs, 1, mv, cfg2)
            key = f"{tag}.window.{mv}{'_activeonly' if active_stdup else ''}"
            out[key + ".X_raw"], out[key + ".X_env"] = Xr, Xe
            _flatten(key + ".meta", pd.DataFrame(rows), out)
    probes = ["A", "a", " R ", "0", 0, 1, 1.0, "1.0", "2", np.nan, None, "", "None", 3.7, "R2"]
    out["status_mode"] = np.array([str(pp.normalize_status_mode(p)) for p in probes])
    for i, series in enumerate([["A", "A", "R"], ["A", "R"], [np.nan, np.nan, "A"], [], ["0", "0", 1.0, 1.0, 1.0]]):
        m, c = pp.majority_label_with_conf(pd.Series(series, dtype=object))
        out[f"majority.{i}"] = np.array([str(m), repr(float(c))])
    return out


def group_classical(data_root):
    import pandas as pd
    import train.train_classical_loso as tcl
    import experiments.run_streaming_norm_loso as rsn
    import stats.analyze_between_subject_variance as abv
    out = {}
    X = tcl.load_features_npz(FEAT72)
    meta = pd.read_csv(FEAT72_META)
    subjects = meta["subject"].astype(int).to_numpy()
    y, label_map = tcl.encode_labels(meta["movement"].astype(str).to_numpy())
    out["load.X_sha_rows"] = X[::997]
    out["encode.y"], out["encode.map"] = y, np.array(sorted(f"{k}={v}" for k, v in label_map.items()))
    Xz = tcl.per_subject_zscore(X.astype(np.float32), subjects)
    out["per_subject_zscore"] = Xz
    sel = np.isin(subjects, [1, 2, 3, 4])
    tr, te = sel & (subjects != 4), subjects == 4
    for method in ("mi", "rfe"):
        a, b, _, nf = tcl.apply_feature_selection(method, 36, Xz[tr][::3], y[tr][::3], Xz[te], seed=42)
        out[f"featsel.{method}.Xtr"], out[f"featsel.{method}.Xte"], out[f"featsel.{method}.n"] = a, b, np.array(nf)
    tcol = next(c for c in rsn.TIME_COL_CANDIDATES if c in meta.columns)
    mask = subjects <= 5
    out["transductive"] = rsn.per_subject_transductive(X.astype(np.float64), subjects, mask)
    s1 = subjects == 1
    Xs, order = X[s1].astype(np.float64), np.argsort(meta.loc[s1, tcol].to_numpy(), kind="stable")
    mu, sd = rsn.causal_calib_stats(Xs[order], 100)
    out["calib.mu"], out["calib.sd"] = mu, sd
    for mode in ("transductive", "calib", "running"):
        out[f"normalise_test.{mode}"] = rsn.normalise_test_subject(Xs, order, mode, 100, 20)
    Xl = X[np.isin(subjects, range(1, 7))].astype(np.float64)
    sl, yl = subjects[np.isin(subjects, range(1, 7))], y[np.isin(subjects, range(1, 7))]
    for name in ("rung0_global_z",):
        out[f"ladder.{name}"] = getattr(abv, name)(Xl)
    for name in ("rung1_mean_center", "rung2_scale_only", "rung3_mean_scale", "rung4_full_whiten_recolor"):
        out[f"ladder.{name}"] = getattr(abv, name)(abv.rung0_global_z(Xl), sl)
    out["ladder.sym_sqrt"] = abv.sym_sqrt(np.cov(Xl[:, :10].T), 1e-6)
    out["ladder.sym_invsqrt"] = abv.sym_invsqrt(np.cov(Xl[:, :10].T), 1e-6)
    idx = abv.stratified_subsample(yl, sl, 50, 42)
    out["ladder.subsample"] = np.asarray(idx)
    Z = abv.rung3_mean_scale(abv.rung0_global_z(Xl), sl)
    g = abv.median_heuristic_gamma(Z)
    out["ladder.gamma"] = np.array(g)
    out["ladder.mmd2"] = np.array(abv.rbf_mmd2(Z[sl == 1][:300], Z[sl == 2][:300], g))
    _flatten("ladder.icc", abv.icc_one_way(Xl[:, 0], sl), out)
    return out


def group_torch(data_root):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    import train.train_cnn_loso as tcn
    import common.cnn_architectures as ca
    import experiments.run_cnn_arch_loso as rca
    out = {}
    _, X_env, meta = fixture_windows(data_root)
    X = X_env.astype(np.float32)                 # (N, C, T), used as stored, as run_cnn_arch_loso.main does
    subjects = meta["subject"].astype(int).to_numpy()
    y = np.array([rca.LABEL_TO_IDX[tcn.normalize_label_to_str(s)] for s in meta["movement"]], dtype=np.int64)
    out["labels"] = np.array(tcn.LABELS)
    Xz = tcn.per_subject_zscore_3d(X, subjects)
    out["per_subject_zscore_3d"] = Xz
    mean, std = tcn.compute_train_norm(X[subjects == 1])
    out["train_norm.mean"], out["train_norm.std"] = mean, std
    out["apply_norm"] = tcn.apply_norm(X[subjects == 2], mean, std)
    _flatten("robust", tcn.apply_norm_robust(X[subjects == 1], X[subjects == 2][:16], X[subjects == 2][16:]), out)
    _flatten("val_subjects", tcn.choose_val_subjects(np.arange(1, 40), 0.15, 42), out)
    out["class_weights"] = tcn.class_weights_from_y(y, 4)
    out["label_norm"] = np.array([tcn.normalize_label_to_str(v) for v in ["1.0", 1, "WAK", " dns", 2.0]])
    xb = torch.from_numpy(Xz[:64].copy())
    sig = inspect.signature(tcn.augment_batch)
    for mode in ("none", "gaussian", "chandrop", "timemask", "combined", "gainjitter", "subset", "mpchandrop"):
        torch.manual_seed(123)
        try:
            out[f"augment.{mode}"] = tcn.augment_batch(xb.clone(), mode=mode, sigma=0.1, chandrop_p=0.2,
                                                       mask_frac=0.15, gain_sd=0.4)
        except Exception as e:
            out[f"augment.{mode}"] = np.array(f"error: {type(e).__name__}: {e}")
    xin = torch.from_numpy(Xz[:48].copy())
    for arch in ("simple", "resnet", "resnet_se", "resnet_nores"):
        torch.manual_seed(42)
        m = ca.build_model(arch, X.shape[1], 4).eval()
        out[f"model.{arch}.params"] = np.array(ca.count_params(m))
        with torch.no_grad():
            out[f"model.{arch}.logits"] = m(xin)
    torch.manual_seed(42)
    m = ca.build_model("resnet_se", X.shape[1], 4, widths=[16, 32, 64], blocks_per_stage=1).eval()
    out["model.resnet_se_w5.params"] = np.array(ca.count_params(m))
    tr, va = subjects == 1, subjects == 2
    for aug in ("none", "chandrop"):
        torch.manual_seed(42)
        m = ca.build_model("resnet_se", X.shape[1], 4)
        m = rca.train_fold(m, Xz[tr], y[tr], Xz[va], y[va], torch.device("cpu"), epochs=2, batch=32,
                           lr=1e-3, patience=7, seed=42, aug_mode=aug)
        loader = torch.utils.data.DataLoader(tcn.WindowsDataset(Xz[va], y[va]), batch_size=64, shuffle=False)
        _flatten(f"train_fold.{aug}.eval", rca.evaluate_with_proba(m, loader, torch.device("cpu")), out)
        out[f"train_fold.{aug}.first_weight"] = next(m.parameters()).detach().numpy()
    return out


STAT_NAMES = {"bca_ci", "bca", "holm", "holm2", "cohens_d_paired", "cohen_dz", "d_paired",
              "wilcoxon_signed_rank", "paired_test", "tost_equivalence", "page_trend_test"}


def group_stats(data_root):
    """Every copy of the duplicated statistics helpers, called on the same inputs, so merging
    them can be checked call-site by call-site."""
    a, b = real_f1_pair()
    diff = a - b
    ps = np.array([0.0012, 0.041, 0.032, 0.21, 0.00049, 0.049])
    attempts = {
        "bca_ci": [lambda f: f(diff)], "bca": [lambda f: f(diff)],
        "holm": [lambda f: f(ps.copy()), lambda f: f(list(ps)), lambda f: f({f"t{i}": p for i, p in enumerate(ps)}),
                 lambda f: f([{"p_raw": p, "p": p, "label": f"t{i}"} for i, p in enumerate(ps)])],
        "holm2": [lambda f: f(0.012, 0.04)],
        "cohens_d_paired": [lambda f: f(a, b)], "cohen_dz": [lambda f: f(a, b), lambda f: f(diff)],
        "d_paired": [lambda f: f(a, b), lambda f: f(diff)],
        "wilcoxon_signed_rank": [lambda f: f(a, b), lambda f: f(diff)],
        "paired_test": [lambda f: f(a, b, "persubj_vs_global", "fam")],
        "tost_equivalence": [lambda f: f(a, b, 1.0)],
        "page_trend_test": [lambda f: f(np.column_stack([b, (a + b) / 2, a]))],
    }
    out = {}
    for path in sorted(p for p in SRC.rglob("*.py") if p.name != "__init__.py"):
        if path.stem == "stats_lib":
            continue          # the library itself is exercised through every call site below
        text = path.read_text(encoding="utf-8-sig")
        names = {n for n in STAT_NAMES
                 if f"def {n}(" in text or re.search(rf"^from (?:common\.)?stats_lib import (?:{n}|\w+ as {n})\b", text, re.M)}
        if not names:
            continue
        funcs = load_functions(path, names)
        for name, fn in sorted(funcs.items()):
            key = f"{path.stem}.{name}"
            for k, call in enumerate(attempts[name]):
                try:
                    res = call(fn)
                except Exception as e:
                    last = f"{type(e).__name__}: {e}"
                    continue
                out[f"{key}.form"] = np.array(k)
                _flatten(key, res, out)
                break
            else:
                out[f"{key}.error"] = np.array(last[:200])
    return out


GROUPS = {"features": group_features, "preprocess": group_preprocess, "classical": group_classical,
          "torch": group_torch, "stats": group_stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(GROUPS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()
    np.random.seed(0)
    res = GROUPS[args.group](Path(args.data_root))
    flat = {}
    for k, v in res.items():
        _flatten(k, v, flat)
    np.savez(args.out, **flat)
    print(f"[unit] {args.group}: {len(flat)} arrays -> {args.out}")


if __name__ == "__main__":
    main()
