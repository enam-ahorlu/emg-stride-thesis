"""KC23 new paired tests: assemble results/kc23_new_tests.csv for KC-F1.

The three KC23 plans end with the same instruction ("every new paired test goes into kc23_new_tests.csv, columns: stage,
contrast, n, statistic, raw_p, dz, BCa_lo, BCa_hi, subjects_improved, source_dir") and docs/plans/RUN_ORDER_KC23.md KC-F1
builds v10-add and v10-replace from that file. No gate wrote it (docs/kc23/KC23_PREREG_CONFORMANCE.md row N-1), and every
stage persists its tests in its own table, so this script reads those tables and nothing else. It never runs a test, never
touches an input, and no gate depends on it: the stages' letters are unaffected by whether it is run.

Two columns are added after the plan's ten, because the stages do not all produce a paired Wilcoxon on a pp difference:
  test            paired_wilcoxon | page_trend  (page_trend: one-sided Page trend across knob values, folds as blocks)
  statistic_unit  pp | factor | blank. `statistic` is the mean paired difference in percentage points for paired_wilcoxon rows
                  of F1, the reduction factor for D2's rows, and blank where the stage did not persist it (Page trend rows).
A field the stage did not persist stays blank. Nothing is back-filled, and `n` is taken from the table, or from the adapter's
declared default (40 SIAT subjects, written in the sources file as `n_from_default`) where the table has no n column.

Rerunnable: the output is rebuilt from scratch, in a fixed order, and replaced atomically. If any present source cannot be read
or lacks the columns its adapter needs, nothing is written and the exit code is 1 (fail closed). A source that does not exist
yet is reported as `absent` (the stage has not run); `--require D1,C3,...` turns an absent source into an error, which is how
KC-F1 should call it. Stages that persist no paired test are listed in the sources file with the reason.

Usage (from the repository root):  python src/kc23/stats/kc23_new_tests.py [--root .] [--out results] [--require STAGE,STAGE,...]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

OUT_COLUMNS = ["stage", "contrast", "n", "statistic", "raw_p", "dz", "BCa_lo", "BCa_hi", "subjects_improved", "source_dir",
               "test", "statistic_unit"]
SOURCE_COLUMNS = ["stage", "file", "status", "rows", "rows_without_p", "n_from_default", "note"]
N_SIAT = 40


class SourceError(Exception):
    pass


def _num(v):
    """float, or None for a missing / NaN value"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _int(v):
    f = _num(v)
    return None if f is None else int(round(f))


def _need(df: pd.DataFrame, cols: list[str], path: Path):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SourceError(f"{path}: lacks column(s) {missing} (has {list(df.columns)})")


def _row(stage, contrast, n, statistic, p, dz, lo, hi, improved, test="paired_wilcoxon", unit="pp") -> dict:
    return {"stage": stage, "contrast": str(contrast), "n": n, "statistic": statistic, "raw_p": p, "dz": dz, "BCa_lo": lo,
            "BCa_hi": hi, "subjects_improved": improved, "test": test, "statistic_unit": unit if statistic is not None else ""}


# ---- adapters: (DataFrame, path) -> (list of rows without source_dir, number of table rows that carry no p, n_from_default)

def _generic(stage: str, label: Callable[[pd.Series], str], p_col="p_raw", effect_col="delta_pp", dz_col="cohens_dz",
             lo_col="bca_lo_pp", hi_col="bca_hi_pp", n_col="n", improved_col="n_improved", default_n: int | None = None):
    def adapt(df: pd.DataFrame, path: Path):
        _need(df, [p_col], path)
        rows, no_p, used_default = [], 0, False
        for _, r in df.iterrows():
            p = _num(r[p_col])
            if p is None:
                no_p += 1
                continue
            n = _int(r[n_col]) if n_col in df.columns else None
            if n is None and default_n is not None:
                n, used_default = default_n, True
            get = lambda c: _num(r[c]) if c and c in df.columns else None
            rows.append(_row(stage, label(r), n, get(effect_col), p, get(dz_col), get(lo_col), get(hi_col),
                             _int(r[improved_col]) if improved_col and improved_col in df.columns else None))
        return rows, no_p, used_default
    return adapt


def _c4(df: pd.DataFrame, path: Path):
    _need(df, ["reading", "feature_set", "gain_vs_freq72_p_raw", "norm_gain_p_raw", "norm_gain_dz"], path)
    rows = []
    for _, r in df.iterrows():
        tag = f"{r['reading']} {r['feature_set']}"
        rows.append(_row("C4", f"{tag}: per-subject F1, new set minus freq72", _int(r["gain_vs_freq72_n"]),
                         _num(r["delta_vs_freq72_pp"]), _num(r["gain_vs_freq72_p_raw"]), _num(r["gain_vs_freq72_dz"]),
                         _num(r["gain_vs_freq72_bca_lo_pp"]), _num(r["gain_vs_freq72_bca_hi_pp"]),
                         _int(r["gain_vs_freq72_n_improved"])))
        rows.append(_row("C4", f"{tag}: per-subject minus global normalization", _int(r["norm_gain_n"]),
                         _num(r["norm_gain_pp"]), _num(r["norm_gain_p_raw"]), _num(r["norm_gain_dz"]),
                         _num(r["norm_gain_bca_lo_pp"]), _num(r["norm_gain_bca_hi_pp"]), _int(r["norm_gain_n_improved"])))
    return rows, 0, False


def _d2(df: pd.DataFrame, path: Path):
    _need(df, ["comparison", "wilcoxon_p", "factor_mean", "n_subjects_ref_higher"], path)
    rows = [_row("D2", r["comparison"], N_SIAT, _num(r["factor_mean"]), _num(r["wilcoxon_p"]), None, None, None,
                 _int(r["n_subjects_ref_higher"]), unit="factor") for _, r in df.iterrows()]
    return rows, 0, True


def _d4(df: pd.DataFrame, path: Path):
    _need(df, ["probe_page_p_raw", "perm_page_p_raw", "f1_wilcoxon_p"], path)
    rows = []
    for _, r in df.iterrows():
        rows.append(_row("D4", "unseen-subject probe falls with dose along mpchandrop (Page trend)", None, None,
                         _num(r["probe_page_p_raw"]), None, None, None, None, test="page_trend"))
        rows.append(_row("D4", "permutation reliance falls with dose along mpchandrop (Page trend)", None, None,
                         _num(r["perm_page_p_raw"]), None, None, None, None, test="page_trend"))
        rows.append(_row("D4", "mpchandrop F1 at its peak dose minus at the highest dose", None, _num(r.get("gap_to_highest_pp")),
                         _num(r["f1_wilcoxon_p"]), None, None, None, None))
    return rows, 0, False


def _d6_gates(df: pd.DataFrame, path: Path):
    _need(df, ["item"], path)
    rows = []
    for _, r in df.iterrows():
        if str(r["item"]) == "mechanism":
            continue                              # the same test is in D6_mechanism.csv, with its effect size
        for meter, col in (("domain probe", "domain_p_raw"), ("unseen-subject probe", "subject_p_raw")):
            if col in df.columns and _num(r[col]) is not None:
                rows.append(_row("D6", f"{r['item']}: {meter} falls with the knob (Page trend)", None, None, _num(r[col]),
                                 None, None, None, None, test="page_trend"))
        if "f1_wilcoxon_p" in df.columns and _num(r["f1_wilcoxon_p"]) is not None:
            rows.append(_row("D6", f"{r['item']}: F1 at the peak knob minus at the last kept knob",
                             None, _num(r.get("gap_to_last_kept_pp")), _num(r["f1_wilcoxon_p"]), None, None, None, None))
    return rows, 0, False


# Registry. stage -> list of (file name, adapter). Files are looked for as results/kc23_*/<file> (one row set per directory).
SOURCES: list[tuple[str, str, Callable]] = [
    ("C2", "C2_tests.csv", _generic("C2", lambda r: r["comparison"])),
    ("C2", "C2_variant_penalties.csv", _generic("C2", lambda r: f"{r['comparison']} [variant {r['variant']}]")),
    ("C3", "C3_tests.csv", _generic("C3", lambda r: f"{r['family']}: {r['comparison']}")),
    ("C4", "C4_tests.csv", _c4),
    ("D1", "D1_contrasts_verdict.csv", _generic("D1", lambda r: r["contrast"], p_col="p_raw", effect_col="mean_diff_pp",
                                                 dz_col="dz", n_col="n", default_n=N_SIAT)),
    ("D2", "D2_detail.csv", _d2),
    ("D4", "D4_detail.csv", _d4),
    ("D6", "D6_gates.csv", _d6_gates),
    ("D6", "D6_mechanism.csv", _generic("D6", lambda r: f"advc minus adv at lambda_max {r['lambda_max']:g}", p_col="wilcoxon_p",
                                        effect_col="advc_minus_adv_pp", dz_col="dz", lo_col=None, hi_col=None, n_col="n",
                                        default_n=N_SIAT)),
    ("D6", "D6_secondary_contrasts.csv", _generic("D6", lambda r: r["contrast"], p_col="wilcoxon_p", effect_col="mean_diff_pp",
                                                  dz_col="dz", n_col="n", default_n=N_SIAT)),
    ("S1", "S1_tests.csv", _generic("S1", lambda r: f"{r['comparison']} ({r['best_supervised_arm']})")),
    ("S1", "S1_k_curve.csv", _generic("S1", lambda r: f"{r['arm']} minus L0 at K={r['K']:g}", dz_col=None, lo_col=None,
                                      hi_col=None, n_col="n", default_n=N_SIAT)),
    ("S1", "S1_sft_vs_l1.csv", _generic("S1", lambda r: f"S-ft minus L1 at K={r['K']:g}", lo_col=None, hi_col=None, n_col="n",
                                        default_n=N_SIAT)),
]

# Stages whose gates persist no paired test with a p-value. Listed in the sources file so the absence is a stated fact.
NONE_BY_DESIGN = {
    "C1": "nested selection audit: optimism and the chosen combiner per fold, no paired test",
    "C5": "leak decomposition: letters from fixed point thresholds on mean F1, no p-values",
    "C6": "ladder over-alignment: letters from fixed thresholds and the subject probe, no p-values",
    "D3": "augmentation axis: letters from realization means against fixed thresholds, no p-values",
    "D5": "ENABL3S replication: sign agreement across the 10 subjects, no p-values",
    "S2": "transitions, decision delay, window trade: descriptive medians and rates, no paired test",
    "S3": "active-only benchmark: descriptive table, no paired test",
}


def _skip_dir(d: Path) -> bool:
    return "_INVALID" in d.name or "__NOPREDS" in d.name or (d / "SUPERSEDED.md").exists()


def collect(root: Path, require: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    results = root / "results"
    out_rows, src_rows, errors = [], [], []
    found_stage, seen = set(), {}
    for stage, fname, adapter in SOURCES:
        paths = sorted(p for p in results.glob(f"kc23_*/{fname}") if not _skip_dir(p.parent))
        if not paths:
            src_rows.append({"stage": stage, "file": fname, "status": "absent", "rows": 0, "rows_without_p": 0,
                             "n_from_default": False, "note": "no such file under results/kc23_*: the stage has not produced it"})
            continue
        for path in paths:
            rel = path.relative_to(root).as_posix()
            try:
                df = pd.read_csv(path)
                rows, no_p, used_default = adapter(df, path)
            except (SourceError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, KeyError, ValueError) as e:
                errors.append(f"{rel}: {type(e).__name__}: {e}")
                continue
            for r in rows:
                r["source_dir"] = path.parent.relative_to(root).as_posix()
                if r["raw_p"] is None or not (0.0 <= r["raw_p"] <= 1.0):
                    errors.append(f"{rel}: contrast {r['contrast']!r} has p = {r['raw_p']}, outside [0, 1]")
            if not rows and no_p == 0:
                errors.append(f"{rel}: present but holds no rows")
            found_stage.add(stage)
            kept, dropped = [], []
            for r in rows:
                first = seen.get((stage, r["source_dir"], r["raw_p"], r["statistic"]))
                if first is not None:
                    dropped.append(f"{r['contrast']!r} (same test as {first!r})")      # one test, listed once: the family counts it once
                else:
                    seen[(stage, r["source_dir"], r["raw_p"], r["statistic"])] = r["contrast"]
                    kept.append(r)
            out_rows.extend(kept)
            src_rows.append({"stage": stage, "file": rel, "status": "included", "rows": len(kept), "rows_without_p": no_p,
                             "n_from_default": used_default,
                             "note": ("dropped as exact duplicates: " + "; ".join(dropped)) if dropped else ""})
    for stage in sorted(require - {s for s, _, _ in SOURCES}):
        errors.append(f"--require {stage}: no source is registered for that stage")
    for stage in sorted(require & {s for s, _, _ in SOURCES}):
        if stage not in found_stage:
            errors.append(f"--require {stage}: no source file found for that stage")
    for stage, why in NONE_BY_DESIGN.items():
        src_rows.append({"stage": stage, "file": "", "status": "none_by_design", "rows": 0, "rows_without_p": 0,
                         "n_from_default": False, "note": why})
    out = pd.DataFrame(out_rows, columns=[c for c in OUT_COLUMNS if c != "source_dir"] + ["source_dir"])
    dup = out[out.duplicated(["stage", "contrast", "source_dir"], keep=False)]
    if len(dup):
        errors.append("duplicate (stage, contrast, source_dir): " + "; ".join(sorted({f"{a}/{b}/{c}" for a, b, c in
                                                                                    dup[["stage", "contrast", "source_dir"]].itertuples(index=False)})))
    if errors:
        raise SourceError("\n  ".join(errors))
    out = out[OUT_COLUMNS]
    return out, pd.DataFrame(src_rows, columns=SOURCE_COLUMNS)


def _write_atomic(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False, float_format="%.10g")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def run(root: Path, out_dir: Path, require: set[str]) -> int:
    try:
        tests, sources = collect(root, require)
    except SourceError as e:
        print(f"[new-tests] FAIL (nothing written):\n  {e}", file=sys.stderr)
        return 1
    _write_atomic(tests, out_dir / "kc23_new_tests.csv")
    _write_atomic(sources, out_dir / "kc23_new_tests_sources.csv")
    by_stage = tests.groupby("stage").size().to_dict()
    absent = sorted({s for s, st in zip(sources["stage"], sources["status"]) if st == "absent"} - set(by_stage))
    print(f"[new-tests] {len(tests)} tests written to {out_dir / 'kc23_new_tests.csv'}: "
          + ", ".join(f"{k} {v}" for k, v in sorted(by_stage.items())))
    if absent:
        print(f"[new-tests] stages with no source file yet (not run): {', '.join(absent)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--out", default=None, help="output directory (default: <root>/results)")
    ap.add_argument("--require", default="", help="comma-separated stages whose source must exist (KC-F1 passes the full list)")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    return run(root, Path(a.out) if a.out else root / "results", {s.strip() for s in a.require.split(",") if s.strip()})


if __name__ == "__main__":
    sys.exit(main())
