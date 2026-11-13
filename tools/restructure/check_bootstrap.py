#!/usr/bin/env python3
"""
tools/restructure/check_bootstrap.py

Every runnable script in src/<folder>/ that imports a src package (common, stats, train, experiments, ...), at the
top of the file or inside a function, must put src itself on sys.path first, or `python src/<folder>/<name>.py`
fails with ModuleNotFoundError. check_refs.py and import_smoke.py cannot see this because they add src to the
path themselves. This check reads each script's own bootstrap line,
`sys.path.insert(0, str(Path(__file__).resolve().parents[N]))`, and requires parents[N] to be src.
Library modules (no __main__ guard) are skipped: whoever runs them sets the path.

Usage: python tools/restructure/check_bootstrap.py [repo_root]   (exit 1 if any script is flagged)
"""
import ast
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
src = root / "src"
pkgs = {p.name for p in src.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))}
BOOT = re.compile(r"sys\.path\.insert\(0,\s*str\((?:_P|Path)\(__file__\)\.resolve\(\)\.parents\[(\d)\]\)\)")
flagged, checked = [], 0
for p in sorted(src.rglob("*.py")):
    if p.name == "__init__.py":
        continue
    text = p.read_text(encoding="utf-8", errors="replace")
    if "__main__" not in text:
        continue
    try:
        tree = ast.parse(text)
    except SyntaxError:
        continue
    used = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            used.add(n.module.split(".")[0])
        elif isinstance(n, ast.Import):
            used.update(a.name.split(".")[0] for a in n.names)
    used &= pkgs
    if not used:
        continue
    checked += 1
    m = BOOT.search(text)
    if not m:
        flagged.append((p.relative_to(root).as_posix(), sorted(used), "no bootstrap line"))
    elif p.parents[int(m.group(1))] != src:
        flagged.append((p.relative_to(root).as_posix(), sorted(used), f"parents[{m.group(1)}] is not src"))
print(f"scripts importing src packages: {checked}; flagged: {len(flagged)}")
for f in flagged:
    print("  ", *f)
sys.exit(1 if flagged else 0)