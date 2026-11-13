#!/usr/bin/env python3
"""Move scripts into role folders and rewrite everything that names them (restructure blocks R2 to R3).

    python tools/restructure/apply_map.py --map docs/restructure/file_map_proposed.csv --folders common [--apply]

Without --apply it only reports. Standard library only; each file keeps its line endings and BOM.
What it changes, and nothing else:
  1. moves src/<stem>.py to src/<folder>/<stem>.py, adding an empty __init__.py to each new package folder;
  2. rewrites `src/<stem>.py` in text files under src, tests, jobs, scripts, docs and REPRODUCE.md
     (docs/REFACTOR_LOG.md, docs/RESTRUCTURE_PLAN.md and docs/restructure/ are records and are left alone);
  3. rewrites Python imports of a moved stem, by AST position, to package form:
        import X -> import folder.X as X;  import X as Y -> import folder.X as Y;  from X import a -> from folder.X import a
  4. in each moved script, `parents[n]` becomes `parents[n+depth]` and the double `os.path.dirname` root idiom gains `depth` more;
  5. in each moved script that imports a project package, one bootstrap line puts src/ on sys.path.
"""
import argparse, ast, csv, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
TEXT_DIRS = ["src", "tests", "jobs", "scripts", "docs"]
TEXT_SUF = {".py", ".csv", ".txt", ".sh", ".ps1", ".cmd", ".md", ".json", ".yml", ".yaml"}
SKIP_PARTS = {"__pycache__", "_regress", "archive", ".git", ".venv", "restructure"}
SKIP_FILES = {"REFACTOR_LOG.md", "RESTRUCTURE_PLAN.md"}
MARK = "# restructure: src on sys.path"


def read(p):
    b = p.read_bytes()
    bom = b.startswith(b"\xef\xbb\xbf")
    t = b.decode("utf-8-sig", errors="surrogateescape")
    crlf = "\r\n" in t
    return t.replace("\r\n", "\n"), crlf, bom


def write(p, t, crlf, bom):
    if crlf:
        t = t.replace("\n", "\r\n")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8", errors="surrogateescape"))


def text_files():
    out = []
    for d in TEXT_DIRS:
        for f in (ROOT / d).rglob("*"):
            if (f.is_file() and f.suffix.lower() in TEXT_SUF and f.name not in SKIP_FILES
                    and not (SKIP_PARTS & set(f.relative_to(ROOT).parts))):
                out.append(f)
    rp = ROOT / "REPRODUCE.md"
    if rp.exists():
        out.append(rp)
    return out


def dotted(folder):
    return folder.replace("/", ".")


def rewrite_imports(t, mapping):
    """mapping: stem -> folder. Returns new text."""
    try:
        tree = ast.parse(t)
    except SyntaxError:
        return t, "unparseable"
    lines = t.split("\n")
    edits = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module in mapping:
            edits.append(n)
        elif isinstance(n, ast.Import) and any(al.name in mapping for al in n.names):
            edits.append(n)
    for n in sorted(edits, key=lambda e: (-e.lineno, -e.col_offset)):
        first, last, col = n.lineno - 1, n.end_lineno - 1, n.col_offset
        indent = lines[first][:col]
        seg = "\n".join(lines[first:last + 1])[col:]
        if last == first:
            seg = lines[first][col:n.end_col_offset]
            tail = lines[first][n.end_col_offset:]
        else:
            tail = lines[last][n.end_col_offset:]
            seg = "\n".join([lines[first][col:]] + lines[first + 1:last] + [lines[last][:n.end_col_offset]])
        if isinstance(n, ast.ImportFrom):
            new = re.sub(r"^from(\s+)" + re.escape(n.module), lambda m: "from" + m.group(1) + dotted(mapping[n.module]) + "." + n.module, seg, count=1)
        else:
            parts = []
            for al in n.names:
                if al.name in mapping:
                    parts.append(f"import {dotted(mapping[al.name])}.{al.name} as {al.asname or al.name}")
                else:
                    parts.append("import " + al.name + (f" as {al.asname}" if al.asname else ""))
            new = ("\n" + indent).join(parts)
        lines[first:last + 1] = [indent + new + tail]
    return "\n".join(lines), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--folders", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    want = set(a.folders.split(","))
    full = {r["script"]: r["proposed_folder"] for r in csv.DictReader(open(ROOT / a.map))}
    moves = {s: f for s, f in full.items() if f in want and (SRC / f"{s}.py").exists()}
    placed = {s: f for s, f in full.items() if (SRC / f / f"{s}.py").exists()}
    everything = {**placed, **moves}
    top_pkgs = sorted({f.split("/")[0] for f in everything.values()})
    print(f"to move: {len(moves)}; already placed: {len(placed)}")
    new_text, notes = {}, []
    for f in text_files():
        t0, crlf, bom = read(f)
        t = t0
        for s, fol in moves.items():
            t = re.sub(rf"(?<![A-Za-z0-9_/\\])src/{s}\.py", f"src/{fol}/{s}.py", t)
        if f.suffix == ".py":
            t, err = rewrite_imports(t, moves)
            if err:
                notes.append(f"UNPARSEABLE {f.relative_to(ROOT)}")
        new_text[f] = (t, crlf, bom, t != t0)
    plan = []
    for s, fol in moves.items():
        old, new = SRC / f"{s}.py", SRC / fol / f"{s}.py"
        t, crlf, bom, _ = new_text.get(old) or (*read(old), False)
        depth = len(fol.split("/"))
        t = re.sub(r"parents\[(\d)\]", lambda m: f"parents[{int(m.group(1)) + depth}]", t)
        idiom = r"os\.path\.dirname\(os\.path\.dirname\(os\.path\.abspath\(__file__\)\)\)"
        t = re.sub(idiom, lambda m: "os.path.dirname(" * depth + m.group(0) + ")" * depth, t)
        if re.search(r"\.parent\.parent", t):
            notes.append(f"CHECK other root idiom in {s}")
        if MARK not in t and re.search(r"^[ \t]*(?:from|import)[ \t]+(?:" + "|".join(top_pkgs) + r")\.", t, re.M):
            tree = ast.parse(t)
            body = tree.body
            idx = 1 if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str) else 0
            while idx < len(body) and isinstance(body[idx], ast.ImportFrom) and body[idx].module == "__future__":
                idx += 1
            ln = body[idx - 1].end_lineno if idx else 0
            lines = t.split("\n")
            lines[ln:ln] = [f"import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[{depth}]))  {MARK}"]
            t = "\n".join(lines)
        plan.append((old, new, t, crlf, bom))
    nchanged = sum(1 for v in new_text.values() if v[3])
    print(f"files with rewritten text: {nchanged}; scripts to move: {len(plan)}")
    for n in notes:
        print(n)
    if not a.apply:
        return
    for old, new, t, crlf, bom in plan:
        parts = Path(*new.relative_to(SRC).parts[:-1]).parts
        for i in range(1, len(parts) + 1):
            d = SRC.joinpath(*parts[:i])
            d.mkdir(exist_ok=True)
            if not (d / "__init__.py").exists():
                (d / "__init__.py").write_text("")
        old.rename(new)
        write(new, t, crlf, bom)
    moved_old = {p[0] for p in plan}
    for f, (t, crlf, bom, ch) in new_text.items():
        if ch and f not in moved_old:
            write(f, t, crlf, bom)
    print("applied")


if __name__ == "__main__":
    main()
