"""
Regression check for the refactor.

  capture   run every case with the code as it stands and keep its outputs as the golden
            reference (_regress/golden/, gitignored; manifest in tests/regression/golden_manifest.json).
            Do this once, on the unrefactored code (tag refactor-base). Also reports how the
            golden outputs compare with the published files.
  check     run the cases again with the current code and compare with the golden reference
            under the precision rule (tests/regression/precision.py). Also compares with the
            published files, for information.

Tiers: quick = function-level cases only; standard = quick + six statistics and ensemble scripts
+ four single-subject SVM LOSO folds; full = standard + p9_attenuation_stats + full Freq-72
feature extraction (about 2.5 GB of RAM).

Courtesy to the KC23 queue: the runner drops itself to below-normal priority (children
inherit it), hides the GPU, runs single-threaded BLAS, and skips any case whose declared
memory need, plus a margin, exceeds the free RAM at the moment it would start.

Script cases run in a sandbox: a mirror of this worktree (everything but .git, src, tests,
logs and the virtual environments) plus a fresh copy of src/. Most statistics scripts write
into tracked paths, so the files they wrote are copied out and then restored from the
worktree, leaving the sandbox ready for the next case. The worktree itself is only ever
written under _regress/ (golden reference and reports), and nothing is written to
--data-root. REGRESS_SANDBOX moves the sandbox (for example to a local disk when the
worktree is reached over a network mount).

    python tests/regression/run_regression.py capture --tier standard
    python tests/regression/run_regression.py check --tier quick
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import precision as P  # noqa: E402

SCRATCH = Path(os.environ.get("REGRESS_SCRATCH", str(REPO / "_regress")))
GOLDEN = SCRATCH / "golden" / sys.platform      # one golden reference per environment
MANIFEST = HERE / "golden_manifest.json"
DEFAULT_DATA_ROOT = REPO.parent / "emg-stride-thesis"
MEM_MARGIN_GB = 0.5
COMMIT_RESERVE_GB = 3.0   # free commit always left for the queue
STEM = "freq_windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_ext"
FEAT = f"data/features_out/{STEM}.npz"
FEAT_META = "data/features_out/freq_windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_meta.csv"
SANDBOX = Path(os.environ.get("REGRESS_SANDBOX", str(SCRATCH / "sandbox")))
MIRROR_SKIP = {".git", "_regress", "src", "tests", "logs", ".venv", ".venv-verify", ".venv_stats",
               ".idea", ".vscode", ".claude", ".pytest_cache", "__pycache__"}

UNIT_GROUPS = {  # group: (tier, memory GB, timeout s)
    "stats": ("quick", 0.4, 900), "preprocess": ("quick", 0.4, 300), "features": ("quick", 0.5, 600),
    "classical": ("quick", 0.8, 900), "torch": ("quick", 1.0, 900),
}

# Script cases. "auto" outputs: whatever the script wrote inside the repository.
# "explicit" outputs: {file the run writes (relative to the run dir): published file, rows keyed by column or None}.
SCRIPT_CASES = {
    "window_ablation_stats": dict(tier="standard", mem=0.6, timeout=1800, outputs="auto",
                                  cmd=["src/stats/window_ablation_stats.py"]),
    "recompute_unified_fdr_v8": dict(tier="standard", mem=0.4, timeout=600, outputs="auto",
                                     cmd=["src/stats/recompute_unified_fdr_v8.py"]),
    "recompute_unified_fdr_v9": dict(tier="standard", mem=0.4, timeout=600, outputs="auto",
                                     cmd=["src/stats/recompute_unified_fdr_v9.py"]),
    "ensemble_v2_combine": dict(tier="standard", mem=0.6, timeout=900, outputs="auto",
                                cmd=["src/experiments/ensemble_v2_combine.py"]),
    # p9 takes over 3 minutes (permutations and bootstraps in pure Python), so it sits in the full tier
    "p9_attenuation_stats": dict(tier="full", mem=0.6, timeout=3600, outputs="auto",
                                 cmd=["src/stats/p9_attenuation_stats.py"]),
    # rank-agreement statistics with 10,000-draw shuffle nulls (added in block 8)
    "p2_rank_transfer_stats": dict(tier="full", mem=0.5, timeout=3600, outputs="auto",
                                   cmd=["src/stats/p2_rank_transfer_stats.py"]),
    "p8_informativeness_stats": dict(tier="full", mem=0.8, timeout=3600, outputs="auto",
                                     cmd=["src/stats/p8_informativeness_stats.py"]),
    "critique_stats": dict(tier="standard", mem=0.4, timeout=900, outputs="auto",
                           cmd=["src/stats/critique_stats.py"]),
    "optimization_statistical_tests": dict(tier="standard", mem=0.4, timeout=900, outputs="auto",
                                           cmd=["src/stats/optimization_statistical_tests.py"]),
    "extract_freq72": dict(
        tier="full", mem=2.5, timeout=3600, outputs="explicit",
        cmd=["src/data/extract_features.py", "--npz", "{DATA}/data/windows/windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR.npz",
             "--meta", "data/windows/windows_WAK_UPS_DNS_STDUP_v1_meta_w250_ov50_conf60_AorR.csv",
             "--out-dir", "{RUN}", "--prefix", "freq", "--freq", "--no-wavelet"],
        files={f"{STEM}.npz": (FEAT, None),
               "freq_windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_base.npz": (None, None),
               "freq_windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_meta.csv": (FEAT_META, None)}),
    # Preprocessing from the raw recordings, subjects 1 to 3, with the published 250 ms archive's settings
    # (data/windows/windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_cfg.json). The published reference is
    # those subjects' rows of the archive, streamed out of it. {RAW_SIAT}: REGRESS_RAW_SIAT, or the SIAT-LLMD
    # folder under --data-root.
    "preprocess_s1to3": dict(
        tier="standard", mem=1.2, timeout=1800, outputs="explicit",
        cmd=["src/data/preprocess_emg.py", "--base-dir", "{RAW_SIAT}", "--subjects", "1-3",
             "--out-npz", "{RUN}/w.npz", "--out-meta", "{RUN}/w_meta.csv",
             "--win-ms", "250", "--overlap", "0.5", "--min-conf", "0.6"],
        subset=dict(npz="data/windows/windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR.npz",
                    meta="data/windows/windows_WAK_UPS_DNS_STDUP_v1_meta_w250_ov50_conf60_AorR.csv",
                    subjects=(1, 2, 3)),
        files={"w.npz": ("@subset_npz", None), "w_meta.csv": ("@subset_meta", None),
               "w_meta_summary.csv": (None, None)}),
    # Ext-54: the default configuration (wavelet energy on, no frequency features)
    "extract_ext54": dict(
        tier="full", mem=2.5, timeout=3600, outputs="explicit",
        cmd=["src/data/extract_features.py", "--npz", "{DATA}/data/windows/windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR.npz",
             "--meta", "data/windows/windows_WAK_UPS_DNS_STDUP_v1_meta_w250_ov50_conf60_AorR.csv",
             "--out-dir", "{RUN}"],
        files={"windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_ext.npz":
               ("data/features_out/windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_ext.npz", None),
               "windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_base.npz":
               ("data/features_out/windows_WAK_UPS_DNS_STDUP_v1_w250_ov50_conf60_AorR_features_base.npz", None)}),
}
for _norm, _ref, _subjects in (("per_subject", "results/loso_freq_persubj", (1, 2, 3)), ("global", "results/loso_freq", (1,))):
    for _s in _subjects:     # one held-out subject per case, so each case stays short
        SCRIPT_CASES[f"svm_loso_{_norm}_s{_s}"] = dict(
            tier="standard", mem=1.3, timeout=3600, outputs="explicit",
            cmd=["src/train/train_classical_loso.py", "--features", FEAT, "--meta", FEAT_META, "--out", "{RUN}",
                 "--models", "SVM", "--norm-mode", _norm, "--only-heldout", str(_s), "--n-jobs", "1"],
            files={f"{STEM}__SVM_nested_loso_subjectwise.csv":
                   (f"{_ref}/{STEM}__SVM_nested_loso_subjectwise.csv", "heldout_subject")})
TIERS = {"quick": 0, "standard": 1, "full": 2}


# ---------------------------------------------------------------- environment

def be_courteous():
    try:
        import psutil
        p = psutil.Process()
        if os.name == "nt":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(10)
    except Exception as e:
        print(f"[warn] could not lower priority: {e}")


def child_env():
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8",
               MPLBACKEND="Agg")
    return env


def free_gb():
    """Headroom in GB: the smaller of free physical RAM and free commit (RAM plus page file).
    Commit matters as much as RAM: when it runs out, allocations fail outright, which would
    crash a queue job rather than merely slow it down."""
    phys = commit = float("inf")
    try:
        import psutil
        phys = psutil.virtual_memory().available / 1e9
    except Exception:
        pass
    if os.name == "nt":
        import ctypes

        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMSTAT(); m.dwLength = ctypes.sizeof(MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            commit = (m.ullAvailPageFile / 1e9) - COMMIT_RESERVE_GB
    return min(phys, commit)


def code_fingerprint():
    """sha256 over src/*.py in name order: identifies the code under test without needing git."""
    h = hashlib.sha256()
    for p in sorted((REPO / "src").rglob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def env_info():
    info = {"python": sys.version.split()[0], "platform": sys.platform}
    for mod in ("numpy", "scipy", "pandas", "sklearn", "torch", "pywt"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    info["commit"] = r.stdout.strip() if r.returncode == 0 else "unknown"
    info["src_sha256"] = code_fingerprint()
    return info


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- running

def _walk_files(root: Path, skip: set):
    for dirpath, dirs, files in os.walk(root):
        d = Path(dirpath)
        dirs[:] = [x for x in dirs if not (d == root and x in skip) and x != "__pycache__"]
        for f in files:
            yield d / f


def prepare_sandbox(skip_mirror=False):
    """Mirror the worktree's data, results and figures into SANDBOX (copying only what changed)
    and give it a fresh copy of src/, the code under test. skip_mirror: refresh src/ only."""
    SANDBOX.mkdir(parents=True, exist_ok=True)
    n = 0
    for src_path in ([] if skip_mirror else _walk_files(REPO, MIRROR_SKIP)):
        rel = src_path.relative_to(REPO)
        dst = SANDBOX / rel
        try:
            st = src_path.stat()
            if dst.exists():
                ds = dst.stat()
                if ds.st_size == st.st_size and int(ds.st_mtime) == int(st.st_mtime):
                    continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst); n += 1
        except OSError as e:
            print(f"[warn] mirror {rel}: {e}")
    if (SANDBOX / "src").exists():
        shutil.rmtree(SANDBOX / "src")
    shutil.copytree(REPO / "src", SANDBOX / "src", ignore=shutil.ignore_patterns("__pycache__"))
    print(f"[sandbox] {SANDBOX}: {n} files refreshed, src copied", flush=True)


def snapshot():
    snap = {}
    for p in _walk_files(SANDBOX, {"src"}):
        try:
            snap[p] = p.stat().st_mtime_ns
        except OSError:
            pass
    return snap


def written_since(before):
    after = snapshot()
    return sorted(p for p, m in after.items() if before.get(p) != m)


def restore(paths):
    """Put back the worktree's version of every file a case changed; files the worktree does not
    have are left in place (harmless: outputs are detected by modification, not by presence)."""
    for p in paths:
        orig = REPO / p.relative_to(SANDBOX)
        if orig.exists():
            shutil.copy2(orig, p)


def run_cmd(cmd, log_path, timeout, cwd=REPO):
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            r = subprocess.run([sys.executable, "-u", *cmd], cwd=cwd, env=child_env(), stdout=log,
                               stderr=subprocess.STDOUT, timeout=timeout)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, time.time() - t0


def tail(path, n=12):
    try:
        return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def filter_rows(ref_text, new_text, key):
    """Keep only the published rows whose key the run produced, in the run's order."""
    r = list(csv.reader(io.StringIO(ref_text)))
    n = list(csv.reader(io.StringIO(new_text)))
    ki_r, ki_n = r[0].index(key), n[0].index(key)
    by_key = {row[ki_r]: row for row in r[1:]}
    rows = [r[0]] + [by_key.get(row[ki_n], ["<missing>"] * len(r[0])) for row in n[1:]]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    buf2 = io.StringIO()
    csv.writer(buf2, lineterminator="\n").writerows(n)
    return buf.getvalue(), buf2.getvalue()


def compare_pair(ref_path, new_path, key=None, ignore=(), published=False):
    """published=True: the reference was written by an earlier version of the script, so CSVs are
    compared on their shared columns. Golden comparisons always require the same columns."""
    if key:
        rt, nt = filter_rows(Path(ref_path).read_text(encoding="utf-8"), Path(new_path).read_text(encoding="utf-8"), key)
        return P.compare_csv_text(rt, nt, ignore, shared_columns_only=published)
    if published and Path(ref_path).suffix.lower() == ".csv":
        rt, nt = Path(ref_path).read_text(encoding="utf-8"), Path(new_path).read_text(encoding="utf-8")
        return P.compare_csv_text(rt, nt, ignore, shared_columns_only=True)
    return P.compare_files(ref_path, new_path, ignore)


# ---------------------------------------------------------------- cases

def run_unit(group, run_dir, data_root):
    out = run_dir / f"unit_{group}.npz"
    rc, secs = run_cmd([str(HERE / "unit_cases.py"), "--group", group, "--out", str(out),
                        "--data-root", str(data_root)], run_dir / f"unit_{group}.log", UNIT_GROUPS[group][2])
    return rc, secs, ({f"unit_{group}.npz": out} if rc == 0 else {})


def run_script(name, spec, run_dir, data_root):
    case_dir = run_dir / name
    (case_dir / "out").mkdir(parents=True, exist_ok=True)     # some scripts expect their output folder to exist
    raw_siat = os.environ.get("REGRESS_RAW_SIAT", str(data_root / "data/raw/SIAT_LLMD20230404"))
    cmd = [c.replace("{RUN}", str(case_dir / "out")).replace("{DATA}", str(data_root)).replace("{RAW_SIAT}", raw_siat)
           for c in spec["cmd"]]
    before = snapshot() if spec["outputs"] == "auto" else None
    rc, secs = run_cmd(cmd, case_dir / "run.log", spec["timeout"], cwd=SANDBOX)
    produced = {}
    if spec["outputs"] == "auto":
        written = written_since(before)
        for p in written:
            rel = p.relative_to(SANDBOX).as_posix()
            dest = case_dir / "files" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            produced[rel] = dest
        restore(written)
    else:
        for rel in spec["files"]:
            p = case_dir / "out" / rel
            if p.exists():
                produced[rel] = p
    return rc, secs, produced


def stream_rows(npz_path, key, index):
    """Rows `index` (sorted) of array `key` in a possibly compressed .npz, read as a stream so the
    whole array is never held in memory."""
    import zipfile
    import numpy as np
    import numpy.lib.format as F
    rows = []
    with zipfile.ZipFile(npz_path) as zf, zf.open(f"{key}.npy") as f:
        version = F.read_magic(f)
        shape, fortran, dtype = (F.read_array_header_1_0 if version == (1, 0) else F.read_array_header_2_0)(f)
        assert not fortran
        rowbytes = int(np.prod(shape[1:])) * dtype.itemsize
        pos = 0
        for target in index:
            skip = (int(target) - pos) * rowbytes
            while skip:
                chunk = f.read(min(skip, 1 << 24)); skip -= len(chunk)
            rows.append(np.frombuffer(f.read(rowbytes), dtype=dtype).reshape(shape[1:]).copy())
            pos = int(target) + 1
    return np.stack(rows) if rows else np.empty((0,) + tuple(shape[1:]), dtype=dtype)


def published_subset(name, spec, data_root):
    """Write the published archive's rows for spec['subset']['subjects'] (npz from --data-root, the
    untracked archive; meta from the worktree) to SCRATCH/published/<case>/ and return their paths."""
    import numpy as np
    import pandas as pd
    sub = spec["subset"]
    out = SCRATCH / "published" / name
    out.mkdir(parents=True, exist_ok=True)
    npz_ref, meta_ref = out / "subset.npz", out / "subset_meta.csv"
    if not npz_ref.exists():
        meta_text = (REPO / sub["meta"]).read_text(encoding="utf-8")
        meta = pd.read_csv(io.StringIO(meta_text))
        idx = np.flatnonzero(meta["subject"].isin(sub["subjects"]).to_numpy())
        np.savez(npz_ref, **{k: stream_rows(data_root / sub["npz"], k, idx) for k in ("X_raw", "X_env")})
        lines = meta_text.splitlines(keepends=True)
        meta_ref.write_text(lines[0] + "".join(lines[i + 1] for i in idx), encoding="utf-8")
    return {"@subset_npz": npz_ref, "@subset_meta": meta_ref}


def published_for(name, spec, rel, data_root=None):
    """Return (published file path or temp copy, row key) for an output, or (None, None)."""
    if spec is None:
        return None, None
    if spec["outputs"] == "explicit":
        ref, key = spec["files"][rel]
        if ref is None:          # no published counterpart; golden comparison only
            return None, None
        if ref.startswith("@"):
            return published_subset(name, spec, data_root)[ref], key
        p = REPO / ref
        return (p if p.exists() else None), key
    p = REPO / rel      # the worktree is never written by a case, so its copy is the published one
    return (p if p.exists() else None), None


def selected(tier, only):
    level = TIERS[tier]
    units = [g for g, (t, _, _) in UNIT_GROUPS.items() if TIERS[t] <= level and (not only or f"unit_{g}" in only or g in only)]
    scripts = [n for n, s in SCRIPT_CASES.items() if TIERS[s["tier"]] <= level and (not only or n in only)]
    return units, scripts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["capture", "check", "sandbox"],
                    help="sandbox: only refresh the sandbox mirror (useful before a series of --cases runs)")
    ap.add_argument("--tier", default="standard", choices=list(TIERS))
    ap.add_argument("--cases", default="", help="comma list to restrict to (unit groups as unit_<group>)")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT),
                    help="the main checkout, read only, for the untracked window arrays")
    ap.add_argument("--force", action="store_true", help="capture: overwrite existing golden entries")
    ap.add_argument("--skip-mirror", action="store_true",
                    help="reuse the sandbox mirror as it is and refresh only src/ (after a recent 'sandbox' run)")
    args = ap.parse_args()
    be_courteous()
    if args.mode == "sandbox":
        prepare_sandbox()
        return 0
    data_root = Path(args.data_root)
    only = {c.strip() for c in args.cases.split(",") if c.strip()}
    units, scripts = selected(args.tier, only)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = SCRATCH / "runs" / f"{stamp}_{args.mode}_{sys.platform}"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_all = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    manifest = manifest_all.setdefault(sys.platform, {"cases": {}})
    info = env_info()
    rows = []
    sandbox_ready = False

    def record(case, item, against, res, extra=""):
        rows.append({"case": case, "item": item, "against": against, **res.as_dict(), "note": extra})

    jobs = [("unit_" + g, None, UNIT_GROUPS[g][1]) for g in units] + [(n, SCRIPT_CASES[n], SCRIPT_CASES[n]["mem"]) for n in scripts]
    for case, spec, mem in jobs:
        fg = free_gb()
        if fg < mem + MEM_MARGIN_GB:
            print(f"[skip] {case}: needs {mem} GB + {MEM_MARGIN_GB} margin, {fg:.2f} GB free")
            rows.append({"case": case, "item": "", "against": "", "status": "SKIPPED_LOWMEM",
                         "detail": f"{fg:.2f} GB free, needs {mem + MEM_MARGIN_GB:.1f}", "max_abs_diff": "", "n_diff": "", "note": ""})
            continue
        if args.mode == "capture" and case in manifest["cases"] and not args.force:
            print(f"[skip] {case}: already captured (use --force)")
            continue
        print(f"[run] {case} ({fg:.2f} GB free)", flush=True)
        if spec is None:
            rc, secs, produced = run_unit(case[5:], run_dir, data_root)
        else:
            if not sandbox_ready:
                prepare_sandbox(args.skip_mirror); sandbox_ready = True
            rc, secs, produced = run_script(case, spec, run_dir, data_root)
        print(f"      rc={rc} {secs:.0f}s, {len(produced)} outputs", flush=True)
        if rc != 0 or not produced:
            log = run_dir / (f"{case}.log" if spec is None else f"{case}/run.log")
            rows.append({"case": case, "item": "", "against": "", "status": "ERROR",
                         "detail": f"rc={rc}, {len(produced)} outputs; log tail: {tail(log, 6)}"[:600],
                         "max_abs_diff": "", "n_diff": "", "note": f"{secs:.0f}s"})
            continue
        entry = {"seconds": round(secs), "files": {}}
        for rel, path in sorted(produced.items()):
            ignore = spec.get("ignore", ()) if spec else ()
            if rel.endswith("run_config.json") or rel.endswith(".log"):
                continue
            # published comparison (information in check mode, drift record in capture mode)
            pub, key = published_for(case, spec, rel, data_root)
            pub_res = compare_pair(pub, path, key, ignore, published=True) if pub is not None else None
            if pub_res is not None:
                record(case, rel, "published", pub_res)
            if rel.endswith(".npz") and spec is None:
                import numpy as np
                with np.load(path) as z:
                    errs = [k for k in z.files if k.endswith(".error") or (z[k].dtype.kind == "U" and z[k].ndim == 0 and str(z[k]).startswith("error:"))]
                if errs:
                    record(case, rel, "note", P.Result("IDENTICAL", f"{len(errs)} calls raised (kept as recorded behaviour): {', '.join(errs)[:250]}"))
            gold = GOLDEN / case / rel
            if args.mode == "capture":
                gold.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, gold)
                entry["files"][rel] = {"sha256": sha256(path),
                                       "vs_published": pub_res.status if pub_res else "no published file"}
            else:
                if not gold.exists():
                    record(case, rel, "golden", P.Result("FAIL", "no golden reference for this output"))
                else:
                    record(case, rel, "golden", compare_pair(gold, path, None, ignore))
        if args.mode == "check":
            for rel in manifest["cases"].get(case, {}).get("files", {}):
                if rel not in produced:
                    record(case, rel, "golden", P.Result("FAIL", "output was not produced"))
        if args.mode == "capture":
            entry["env"] = info
            entry["captured"] = stamp
            manifest["cases"][case] = entry
            MANIFEST.write_text(json.dumps(manifest_all, indent=1, sort_keys=True) + "\n")   # after every case

    if args.mode == "capture":
        MANIFEST.write_text(json.dumps(manifest_all, indent=1, sort_keys=True) + "\n")
    fields = ["case", "item", "against", "status", "detail", "max_abs_diff", "n_diff", "note"]
    with open(run_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    write_report(run_dir, args, info, rows)
    bad = [r for r in rows if r["status"] in ("FAIL", "ERROR", "BOUNDARY") and (args.mode == "capture" or r["against"] in ("golden", ""))]
    print(f"[done] {len(rows)} comparisons, report: {run_dir / 'report.md'}")
    return 1 if (args.mode == "check" and bad) or any(r["status"] == "ERROR" for r in rows) else 0


def write_report(run_dir, args, info, rows):
    from collections import Counter
    lines = [f"# Regression {args.mode}, {run_dir.name}", "",
             f"Tier `{args.tier}`; commit `{info['commit'][:10]}`; src sha256 `{info['src_sha256'][:12]}`; {info['platform']}; "
             f"python {info['python']}, numpy {info['numpy']}, scikit-learn {info['sklearn']}, torch {info['torch']}.", ""]
    for against in ("golden", "published", "note", ""):
        sub = [r for r in rows if r["against"] == against]
        if not sub:
            continue
        title = {"golden": "Against the golden reference", "published": "Against the published files",
                 "note": "Notes", "": "Not compared (skipped or errored)"}[against]
        c = Counter(r["status"] for r in sub)
        lines += [f"## {title}", "", ", ".join(f"{k}: {v}" for k, v in sorted(c.items())), ""]
        lines += ["| case | item | status | detail |", "|---|---|---|---|"]
        for r in sub:
            if r["status"] == "IDENTICAL" and not r["detail"]:
                continue
            lines.append(f"| {r['case']} | {r['item']} | {r['status']} | {str(r['detail']).replace('|', '/')[:300]} |")
        lines.append("")
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
