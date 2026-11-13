#!/usr/bin/env python3
"""Reference checker for the restructure (block R1).

Finds every place that names a project script and reports the ones that do not resolve.

Scans: src/**/*.py, jobs/*, scripts/*, tests/**, REPRODUCE.md, docs/**/*.md and docs/**/*.txt.
A reference is `src/<path>.py` or a bare `<name>.py` that matches a script in src/.
A bare name resolves if exactly one script has that stem. A `src/...` path resolves if the file exists.
Also checks in-code imports: `import X` / `from X import ...` where X is a script stem or a dotted
package path (`common.stats_lib`) that must exist under src/.

Usage (from the repository root, with any Python 3.8+):
    python tools/restructure/check_refs.py            # report, exit 1 if anything is broken
    python tools/restructure/check_refs.py --list-dynamic
Read-only: writes nothing.
"""
import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
TEXT_SUFFIXES = {".py", ".csv", ".txt", ".sh", ".ps1", ".cmd", ".md", ".json", ".yml", ".yaml"}
SKIP_PARTS = {"__pycache__", "_regress", "archive", ".git", ".venv", "_superseded"}
SKIP_FILES = {"REFACTOR_LOG.md", "RESTRUCTURE_PLAN.md"}   # records of past states, not live references


def scripts():
    out = {}
    for p in SRC.rglob("*.py"):
        if SKIP_PARTS & set(p.relative_to(ROOT).parts):
            continue
        out.setdefault(p.stem, []).append(p)
    return out


def scan_files():
    for d in ("src", "jobs", "scripts", "tests", "docs"):
        base = ROOT / d
        if not base.exists():
            continue
        for f in base.rglob("*"):
            if (f.is_file() and f.suffix.lower() in TEXT_SUFFIXES and f.name not in SKIP_FILES
                    and not (SKIP_PARTS & set(f.relative_to(ROOT).parts))):
                yield f
    rp = ROOT / "REPRODUCE.md"
    if rp.exists():
        yield rp


PATH_RX = re.compile(r"src[/\\]((?:[A-Za-z0-9_]+[/\\])*)([A-Za-z0-9_]+)\.py")
BARE_RX = re.compile(r"(?<![A-Za-z0-9_/\\.])([A-Za-z][A-Za-z0-9_]*)\.py\b")
DYNAMIC_RX = re.compile(r"""(["'])src[/\\]\1\s*\+|["']src[/\\]["']\s*\+|f["'][^"']*src[/\\]\{[^}]+\}""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-dynamic", action="store_true")
    args = ap.parse_args()
    by_stem = scripts()
    broken, ambiguous, dynamic, nrefs = [], [], [], 0
    for f in scan_files():
        try:
            text = f.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        rel = f.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in PATH_RX.finditer(line):
                nrefs += 1
                sub, stem = m.group(1).replace("\\", "/"), m.group(2)
                if not (SRC / (sub + stem + ".py")).exists():
                    broken.append((rel, lineno, f"src/{sub}{stem}.py"))
            if f.suffix.lower() != ".py" or "src/" in line.replace("\\", "/"):
                for m in BARE_RX.finditer(line):
                    stem = m.group(1)
                    if stem in by_stem and not PATH_RX.search(line[max(0, m.start() - 8):m.end()]):
                        nrefs += 1
                        if len(by_stem[stem]) > 1:
                            ambiguous.append((rel, lineno, stem))
            if DYNAMIC_RX.search(line):
                dynamic.append((rel, lineno, line.strip()[:110]))
        if f.suffix == ".py" and SRC in f.parents or f.parent == SRC:
            try:
                tree = ast.parse(text)
            except SyntaxError as e:
                broken.append((rel, e.lineno or 0, f"syntax error: {e.msg}"))
                continue
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                    mods = [n.module]
                for mod in mods:
                    head = mod.split(".")[0]
                    local_pkg = (SRC / head).is_dir()
                    if local_pkg:
                        target = SRC.joinpath(*mod.split("."))
                        if not (target.with_suffix(".py").exists() or (target / "__init__.py").exists() or target.is_dir()):
                            broken.append((rel, n.lineno, f"import {mod}"))
    # repository-root idioms must still resolve to the repository root
    root_bad = []
    P_RX = re.compile(r"Path\(__file__\)\.resolve\(\)\.parents\[(\d)\]")
    D_RX = re.compile(r"os\.path\.dirname\(os\.path\.dirname\(os\.path\.abspath\(__file__\)\)\)")
    for p in SRC.rglob("*.py"):
        if SKIP_PARTS & set(p.relative_to(ROOT).parts) or p.name == "__init__.py":
            continue
        txt = p.read_text(encoding="utf-8-sig", errors="replace")
        for ln, line in enumerate(txt.splitlines(), 1):
            if "restructure: src on sys.path" in line:
                m = P_RX.search(line)
                if m and p.resolve().parents[int(m.group(1))] != SRC:
                    root_bad.append((p.relative_to(ROOT).as_posix(), ln, "bootstrap does not point at src"))
                continue
            if re.match(r"\s*(ROOT|PROJECT_ROOT|PROJ|CODE|_HERE|REPO)\s*=", line):
                m = P_RX.search(line)
                if m and p.resolve().parents[int(m.group(1))] != ROOT:
                    root_bad.append((p.relative_to(ROOT).as_posix(), ln, "root idiom is not the repository root"))
                nd = line.count("os.path.dirname(")
                if D_RX.search(line) or (nd and "abspath(__file__)" in line):
                    q = Path(p).resolve()
                    for _ in range(nd):
                        q = q.parent
                    if q != ROOT:
                        root_bad.append((p.relative_to(ROOT).as_posix(), ln, "dirname root idiom is not the repository root"))
    print(f"scripts in src: {sum(len(v) for v in by_stem.values())}; references seen: {nrefs}")
    print(f"root idioms not at the repository root: {len(root_bad)}")
    for r in root_bad[:50]:
        print("ROOT   ", *r)
    broken += [r for r in root_bad]
    print(f"broken: {len(broken)}; ambiguous bare names: {len(ambiguous)}; dynamic path builders: {len(dynamic)}")
    for r in broken[:200]:
        print("BROKEN ", *r)
    for r in ambiguous[:50]:
        print("AMBIG  ", *r)
    if args.list_dynamic:
        for r in dynamic:
            print("DYNAMIC", *r)
    sys.exit(1 if broken or ambiguous else 0)


if __name__ == "__main__":
    main()
