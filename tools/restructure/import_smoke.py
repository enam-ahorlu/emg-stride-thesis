import ast, sys, importlib, pathlib, os, traceback
root = pathlib.Path(sys.argv[1]).resolve(); src = root / "src"
sys.path.insert(0, str(src)); os.chdir(root)
bad, ok, skipped = [], 0, []
for p in sorted(src.rglob("*.py")):
    if p.name == "__init__.py" or "__pycache__" in p.parts:
        continue
    t = p.read_text(encoding="utf-8-sig")
    if "__main__" not in t:
        skipped.append(p.stem); continue
    mod = ".".join(p.relative_to(src).with_suffix("").parts)
    try:
        importlib.import_module(mod); ok += 1
    except BaseException as e:
        bad.append((mod, f"{type(e).__name__}: {e}"))
lines = [f"imported ok: {ok}; no __main__ guard (not imported): {len(skipped)}; failed: {len(bad)}"]
lines += [f"FAIL {m} {e[:200]}" for m, e in bad]
open(root / "_regress" / "import_smoke_result.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
