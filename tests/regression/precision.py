"""
The precision rule for the refactor (docs/CODEBASE_MAP.md, section 2), as code.

Statuses, from best to worst:
  IDENTICAL    same bytes, or same values
  WITHIN_RULE  differs only where the rule allows; must be logged in docs/REFACTOR_LOG.md
  BOUNDARY     differs by less than the rule allows, but the 4-decimal rounding flips
               (e.g. 0.123449999 against 0.123450001); needs a person to look at it
  FAIL         differs by more than the rule allows

Text values are first sorted into two kinds. Programs such as pandas write floats at full
precision (the shortest digits that round-trip), so a short-looking value such as 2.12e-10
may be a full-precision number. A CSV column is therefore treated as full precision when any
of its reference values carries FULL_PRECISION_DIGITS or more significant digits, and judged
like a binary array (below). A JSON value is judged the same way on its own digits.
Otherwise the column was rounded on purpose, and its values are judged by the decimals the
column was written with (the most any of its values shows):
  - 5 or fewer decimals: must be the same number.
  - 6 or more: may differ only in the last two digits (|diff| < 10**-(d-2)), must
    still agree once rounded to 4 decimals, and must differ by no more than 0.01% of
    the value (REL_GUARD), so that small numbers cannot change in a leading digit.
  Numbers in scientific notation ('1.5e-07') count the decimals of their mantissa,
  so a two-digit p-value must reproduce exactly.
Binary arrays (.npz, in-memory results) have no written decimals, so they are judged
by significant digits: |diff| <= 1e-6 * |reference| (about six significant digits),
plus the same 4-decimal rounding check. Integer, boolean and string arrays must be exact.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

ORDER = ["IDENTICAL", "WITHIN_RULE", "BOUNDARY", "FAIL"]
REL_TOL_ARRAY = 1e-6
REL_GUARD = 1e-4
FULL_PRECISION_DIGITS = 12
DEFAULT_IGNORE_COLUMNS = {
    "fit_time_sec", "infer_ms_per_window", "wallclock_s", "elapsed_s", "elapsed_sec",
    "timestamp", "time_s", "runtime_s", "seconds",
}


def worst(statuses):
    statuses = list(statuses)
    if not statuses:
        return "IDENTICAL"
    return max(statuses, key=ORDER.index)


class Result:
    """Outcome of comparing one item: a status, a short detail and the largest difference."""

    def __init__(self, status="IDENTICAL", detail="", max_abs_diff=0.0, n_diff=0):
        self.status, self.detail, self.max_abs_diff, self.n_diff = status, detail, max_abs_diff, n_diff

    def merge(self, other: "Result", prefix: str = ""):
        if ORDER.index(other.status) > ORDER.index(self.status):
            self.status = other.status
            if other.detail:
                self.detail = (prefix + other.detail)[:400]
        elif other.detail and not self.detail and other.status != "IDENTICAL":
            self.detail = (prefix + other.detail)[:400]
        self.max_abs_diff = max(self.max_abs_diff, other.max_abs_diff)
        self.n_diff += other.n_diff
        return self

    def as_dict(self):
        return {"status": self.status, "detail": self.detail,
                "max_abs_diff": self.max_abs_diff, "n_diff": self.n_diff}


# ---------------------------------------------------------------- text numbers

def written_decimals(text: str) -> int | None:
    """Decimal places a number was written with ('0.7770' -> 4, '1.5e-07' -> 8). None if not a number."""
    t = text.strip()
    try:
        d = Decimal(t)
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite():
        return 0
    if "e" in t.lower():
        mantissa = t.lower().split("e")[0]
        return len(mantissa.split(".")[1]) if "." in mantissa else 0
    return max(0, -d.as_tuple().exponent)


def significant_digits(text: str) -> int | None:
    try:
        d = Decimal(text.strip())
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite():
        return 0
    return len(d.as_tuple().digits)


def compare_full_precision(fr: float, fn: float, ref: str, new: str) -> Result:
    """Full-precision floats: the binary-array rule (about six significant digits, 4-decimal check)."""
    diff = abs(fn - fr)
    if diff <= REL_TOL_ARRAY * abs(fr):
        if _round4_equal(fr, fn):
            return Result("WITHIN_RULE", f"{ref} -> {new}", diff, 1)
        return Result("BOUNDARY", f"{ref} -> {new} (4-decimal rounding flips)", diff, 1)
    return Result("FAIL", f"{ref} -> {new} (full-precision value, beyond about six significant digits)", diff, 1)


def _round4_equal(a: float, b: float) -> bool:
    return round(a, 4) == round(b, 4)


def compare_text_number(ref: str, new: str, decimals: int | None = None, full_precision: bool | None = None) -> Result:
    """decimals: the precision the value's column was written with (default: this value's own).
    full_precision: treat as a full-precision float (default: decided from this value's digits)."""
    if ref == new:
        return Result()
    d = written_decimals(ref) if decimals is None else decimals
    if full_precision is None:
        full_precision = (significant_digits(ref) or 0) >= FULL_PRECISION_DIGITS
    try:
        fr, fn = float(ref), float(new)
    except ValueError:
        return Result("FAIL", f"{ref!r} -> {new!r}", 0.0, 1)
    if fr == fn or (math.isnan(fr) and math.isnan(fn)):
        return Result()      # same number, written differently
    if d is None or not (math.isfinite(fr) and math.isfinite(fn)):
        return Result("FAIL", f"{ref!r} -> {new!r}", math.inf, 1)
    if full_precision:
        return compare_full_precision(fr, fn, ref, new)
    diff = abs(fn - fr)
    if d <= 5:
        return Result("FAIL", f"{ref} -> {new} (written to {d} decimals, must be exact)", diff, 1)
    if diff < 10.0 ** -(d - 2) and diff <= REL_GUARD * abs(fr):
        if _round4_equal(fr, fn):
            return Result("WITHIN_RULE", f"{ref} -> {new}", diff, 1)
        return Result("BOUNDARY", f"{ref} -> {new} (4-decimal rounding flips)", diff, 1)
    return Result("FAIL", f"{ref} -> {new} (beyond the last two of {d} decimals)", diff, 1)


def compare_cell(ref: str, new: str, decimals=None, full_precision=None) -> Result:
    if ref == new:
        return Result()
    if written_decimals(ref) is not None or ref.strip().lower() in ("nan", "inf", "-inf"):
        return compare_text_number(ref, new, decimals, full_precision)
    # list-like cells such as "[0.1, 0.2]" or "{'C': 1}": compare the numbers inside, text outside
    num = r"-?\d+\.?\d*(?:[eE][-+]?\d+)?"
    if re.sub(num, "#", ref) == re.sub(num, "#", new):
        res = Result()
        for a, b in zip(re.findall(num, ref), re.findall(num, new)):
            res.merge(compare_text_number(a, b))
        return res
    return Result("FAIL", f"{ref[:80]!r} -> {new[:80]!r}", 0.0, 1)


# ---------------------------------------------------------------- files

def _project(rows, cols):
    idx = [rows[0].index(c) for c in cols]
    return [[row[i] if i < len(row) else "" for i in idx] for row in rows]


def compare_csv_text(ref_text: str, new_text: str, ignore_columns=(), shared_columns_only=False) -> Result:
    """shared_columns_only: compare the columns both files have (for published files written by an
    earlier version of a script with fewer columns); the schema change is reported in the detail."""
    if ref_text == new_text:
        return Result()
    ignore = set(ignore_columns) | DEFAULT_IGNORE_COLUMNS
    r = list(csv.reader(io.StringIO(ref_text)))
    n = list(csv.reader(io.StringIO(new_text)))
    if not r or not n:
        return Result("FAIL", "empty file on one side")
    schema_note = ""
    if r[0] != n[0]:
        if not shared_columns_only:
            added = [c for c in n[0] if c not in r[0]]
            removed = [c for c in r[0] if c not in n[0]]
            return Result("FAIL", f"header differs: added {added}, removed {removed}" if (added or removed)
                          else "header differs: same columns, different order")
        shared = [c for c in r[0] if c in n[0]]
        added = [c for c in n[0] if c not in r[0]]
        removed = [c for c in r[0] if c not in n[0]]
        schema_note = f"compared {len(shared)} shared columns (new adds {added}, drops {removed}); "
        r, n = _project(r, shared), _project(n, shared)
        r[0] = n[0] = shared
    if len(r) != len(n):
        return Result("FAIL", f"row count {len(r) - 1} -> {len(n) - 1}")
    header = r[0]
    profile = {}
    for j in range(len(header)):
        decs, sigs = [], []
        for row in r[1:]:
            if j < len(row):
                dd, ss = written_decimals(row[j]), significant_digits(row[j])
                if dd is not None:
                    decs.append(dd); sigs.append(ss or 0)
        profile[j] = (max(decs) if decs else None, bool(sigs) and max(sigs) >= FULL_PRECISION_DIGITS)
    res = Result()
    for i, (rr, nr) in enumerate(zip(r[1:], n[1:]), start=1):
        if len(rr) != len(nr):
            return Result("FAIL", f"row {i}: field count differs")
        for j, (a, b) in enumerate(zip(rr, nr)):
            col = header[j] if j < len(header) else str(j)
            if col in ignore:
                continue
            res.merge(compare_cell(a, b, *profile.get(j, (None, None))), prefix=f"row {i} {col}: ")
    if schema_note:
        res.detail = (schema_note + res.detail)[:400]
    return res


def _walk_json(a, b, path, res: Result, ignore):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            res.merge(Result("FAIL", f"{path}: keys differ"))
            return
        for k in a:
            if k in ignore:
                continue
            _walk_json(a[k], b[k], f"{path}.{k}", res, ignore)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            res.merge(Result("FAIL", f"{path}: length {len(a)} -> {len(b)}"))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _walk_json(x, y, f"{path}[{i}]", res, ignore)
    elif isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        if a != b:
            res.merge(Result("FAIL", f"{path}: {str(a)[:60]} -> {str(b)[:60]}", 0.0, 1))
    else:
        res.merge(compare_text_number(repr(float(a)) if isinstance(a, float) else str(a),
                                      repr(float(b)) if isinstance(b, float) else str(b)), prefix=f"{path}: ")


def compare_json_text(ref_text: str, new_text: str, ignore_keys=()) -> Result:
    if ref_text == new_text:
        return Result()
    try:
        a, b = json.loads(ref_text), json.loads(new_text)
    except json.JSONDecodeError:
        return compare_plain_text(ref_text, new_text)
    res = Result()
    _walk_json(a, b, "$", res, set(ignore_keys))
    return res


def compare_plain_text(ref_text: str, new_text: str) -> Result:
    if ref_text == new_text:
        return Result()
    rl, nl = ref_text.splitlines(), new_text.splitlines()
    for i, (a, b) in enumerate(zip(rl, nl), start=1):
        if a != b:
            return Result("FAIL", f"line {i}: {a[:70]!r} -> {b[:70]!r}", 0.0, 1)
    return Result("FAIL", f"line count {len(rl)} -> {len(nl)}", 0.0, 1)


def compare_array(ref, new, name="") -> Result:
    ref, new = np.asarray(ref), np.asarray(new)
    if ref.shape != new.shape:
        return Result("FAIL", f"{name}: shape {ref.shape} -> {new.shape}")
    if ref.dtype.kind in "fc" or new.dtype.kind in "fc":
        if ref.dtype.kind not in "fciub" or new.dtype.kind not in "fciub":
            return Result("FAIL", f"{name}: dtype {ref.dtype} -> {new.dtype}")
        if ref.dtype != new.dtype:
            dtype_note = f" (dtype {ref.dtype} -> {new.dtype})"
        else:
            dtype_note = ""
        a = ref.astype(np.float64)
        b = new.astype(np.float64)
        if np.array_equal(a, b, equal_nan=True) and not dtype_note:
            return Result()
        if not np.array_equal(np.isnan(a), np.isnan(b)) or not np.array_equal(np.isinf(a), np.isinf(b)):
            return Result("FAIL", f"{name}: NaN/inf pattern differs{dtype_note}")
        fin = np.isfinite(a)
        if not np.array_equal(a[~fin], b[~fin]):
            return Result("FAIL", f"{name}: infinities differ{dtype_note}")
        a, b = a[fin], b[fin]
        diff = np.abs(a - b)
        nd = int(np.count_nonzero(diff))
        mx = float(diff.max()) if diff.size else 0.0
        if nd == 0:
            return Result("WITHIN_RULE" if dtype_note else "IDENTICAL", f"{name}{dtype_note}", 0.0, 0)
        tol = REL_TOL_ARRAY * np.abs(a) + 1e-12 * (float(np.abs(a).max()) if a.size else 0.0)
        if np.all(diff <= tol):
            flips = int(np.count_nonzero(np.round(a, 4) != np.round(b, 4)))
            if flips:
                return Result("BOUNDARY", f"{name}: {nd} values differ, {flips} flip at 4 decimals, max {mx:.3g}{dtype_note}", mx, nd)
            return Result("WITHIN_RULE", f"{name}: {nd} values differ, max {mx:.3g}{dtype_note}", mx, nd)
        k = int(np.argmax(diff - tol))
        return Result("FAIL", f"{name}: {nd} values differ, max {mx:.3g}; worst {a[k]!r} -> {b[k]!r}{dtype_note}", mx, nd)
    if not np.array_equal(ref, new):
        nd = int(np.count_nonzero(ref != new)) if ref.shape == new.shape else -1
        return Result("FAIL", f"{name}: {nd} non-float values differ", 0.0, nd)
    return Result()


# Probe names that changed in a refactor block, each paired with the probe it must equal (see the file's "why").
_ACCEPTED_FILE = Path(__file__).with_name("accepted_key_changes.json")
ACCEPTED_KEY_CHANGES = json.loads(_ACCEPTED_FILE.read_text(encoding="utf-8")) if _ACCEPTED_FILE.exists() else {}


def compare_npz(ref_path: Path, new_path: Path) -> Result:
    if ref_path.read_bytes() == new_path.read_bytes():
        return Result()
    with np.load(ref_path, allow_pickle=False) as r, np.load(new_path, allow_pickle=False) as n:
        acc = ACCEPTED_KEY_CHANGES.get(ref_path.name, {})
        rk, nk = set(r.files), set(n.files)
        removed = {k: v for k, v in acc.get("removed", {}).items() if k in rk - nk and v in nk}
        added = {k: v for k, v in acc.get("added", {}).items() if k in nk - rk and v in rk}
        if rk - set(removed) != nk - set(added):
            return Result("FAIL", f"keys {sorted(r.files)} -> {sorted(n.files)}")
        res = Result()
        for k in r.files:
            res.merge(compare_array(r[k], n[removed[k]] if k in removed else n[k], k))
        for k, golden_key in added.items():
            res.merge(compare_array(r[golden_key], n[k], k))
        return res


def compare_png(ref_path: Path, new_path: Path) -> Result:
    if ref_path.read_bytes() == new_path.read_bytes():
        return Result()
    import matplotlib.image as mpimg
    a, b = mpimg.imread(ref_path), mpimg.imread(new_path)
    if a.shape != b.shape:
        return Result("FAIL", f"image size {a.shape} -> {b.shape}")
    nd = int(np.count_nonzero(np.any(a != b, axis=-1) if a.ndim == 3 else a != b))
    if nd == 0:
        return Result("IDENTICAL", "pixels identical, file metadata differs")
    frac = nd / (a.shape[0] * a.shape[1])
    return Result("FAIL", f"{nd} pixels differ ({frac:.4%})", 0.0, nd)


def compare_files(ref_path: Path, new_path: Path, ignore_columns=()) -> Result:
    ref_path, new_path = Path(ref_path), Path(new_path)
    if not new_path.exists():
        return Result("FAIL", "output missing")
    suf = ref_path.suffix.lower()
    if suf == ".npz":
        return compare_npz(ref_path, new_path)
    if suf == ".npy":
        return compare_array(np.load(ref_path), np.load(new_path), ref_path.name)
    if suf == ".png":
        return compare_png(ref_path, new_path)
    rb, nb = ref_path.read_bytes(), new_path.read_bytes()
    if rb == nb:
        return Result()
    rt, nt = rb.decode("utf-8", "replace"), nb.decode("utf-8", "replace")
    if suf == ".csv":
        return compare_csv_text(rt, nt, ignore_columns)
    if suf == ".json":
        return compare_json_text(rt, nt, ignore_columns)
    if suf in (".md", ".txt", ".tex", ".html"):
        return compare_plain_text(rt, nt)
    return Result("FAIL", "binary file differs")
