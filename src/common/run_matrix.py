"""
src/common/run_matrix.py

Generic runner for an experiment matrix: each run is one trainer command. The experiment orchestrators
(run_norm_ablation_loso, run_cnn_norm_ablation_loso, run_cnn_augmentation_loso, run_classical_featsel_loso and the
two global-normalization wrappers) used to repeat the same loop (print a banner, launch the trainer, time it, print
a summary). They now hold only their condition table and command-line flags and call run_matrix().
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def select(table, only=None, skip=()):
    """Rows of table (list of dicts with a 'name') kept by an optional include list and an exclude collection."""
    only = None if only is None else set(only)
    return [r for r in table if (only is None or r["name"] in only) and r["name"] not in set(skip)]


def command(python, trainer, template, **fields):
    """[python, trainer] followed by the template arguments, each filled from fields (str.format)."""
    return [str(python), str(trainer)] + [a.format(**fields) for a in template]


def run_matrix(runs, *, cwd=None, strict=False, title="", done_note=""):
    """Run each (label, cmd, notes) in order and print a per-run summary.

    notes are extra lines printed under the banner. A failed run is reported and the matrix carries on; with
    strict=True the process exits with status 1 at the end if any run failed. Returns a list of
    (label, returncode, seconds)."""
    if title:
        print(title)
    t_all = time.perf_counter()
    rows = []
    for label, cmd, notes in runs:
        print(f"\n{'=' * 70}")
        print(f"[run] {label}")
        for n in notes:
            print(f"[run] {n}")
        print(f"[cmd] {' '.join(cmd)}")
        print(f"{'=' * 70}\n")
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, cwd=None if cwd is None else str(cwd), check=False).returncode
        dt = time.perf_counter() - t0
        print(f"[done] {label} finished in {dt / 60:.1f} min" if rc == 0
              else f"[WARN] {label} exited with code {rc} after {dt / 60:.1f} min")
        rows.append((label, rc, dt))
    print(f"\n{'=' * 70}\n[summary] Per-run status and timing:")
    for label, rc, dt in rows:
        print(f"  {label:<24} {'OK  ' if rc == 0 else 'FAIL'} {dt / 60:6.1f} min")
    print(f"  {'TOTAL':<24}      {(time.perf_counter() - t_all) / 60:6.1f} min\n{'=' * 70}")
    failed = [r for r in rows if r[1] != 0]
    if failed and strict:
        print(f"{len(failed)} run(s) FAILED. Check the log above.")
        sys.exit(1)
    print(f"DONE{done_note}: {len(rows) - len(failed)} of {len(rows)} run(s) succeeded.")
    return rows