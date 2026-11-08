"""Register outputs produced outside run_regression.py as a case's golden reference.

For a case too long to run inside one sandbox command (the sandbox stops every command after about
three minutes, and background processes do not survive), the unrefactored script is run some other
way, for example in pieces (see docs/REFACTOR_LOG.md, block 7), into a folder laid out like the
repository. This script then records those outputs exactly as `run_regression.py capture` would:
it copies them into the golden folder, writes the manifest entry (sha256 per file, the comparison
with the published file, the environment, and the fingerprint of the source folder that produced
them), and prints the comparison with the published files.

    python3 tests/regression/register_golden.py CASE OUTPUT_ROOT SRC_DIR SECONDS REL [REL ...]

OUTPUT_ROOT holds the outputs at their repository-relative paths (REL); SRC_DIR is the src/ folder
that produced them (its fingerprint goes into the manifest); SECONDS is the total compute time.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_regression as R  # noqa: E402


def fingerprint(src_dir: Path) -> str:
    h = hashlib.sha256()   # the same definition as run_regression.code_fingerprint
    for p in sorted(src_dir.glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def main() -> int:
    case, out_root, src_dir, seconds, rels = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), sys.argv[5:]
    spec = R.SCRIPT_CASES[case]
    manifest_all = json.loads(R.MANIFEST.read_text()) if R.MANIFEST.exists() else {}
    manifest = manifest_all.setdefault(sys.platform, {"cases": {}})
    entry = {"seconds": round(seconds), "files": {}}
    for rel in rels:
        path = out_root / rel
        pub, key = R.published_for(case, spec, rel)
        pub_res = R.compare_pair(pub, path, key, spec.get("ignore", ()), published=True) if pub is not None else None
        print(f"{rel}: vs published {pub_res.status if pub_res else 'no published file'}"
              + (f" ({pub_res.detail})" if pub_res and pub_res.detail else ""))
        gold = R.GOLDEN / case / rel
        gold.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, gold)
        entry["files"][rel] = {"sha256": R.sha256(path), "vs_published": pub_res.status if pub_res else "no published file"}
    info = R.env_info()
    info["src_sha256"] = fingerprint(src_dir)
    info["commit"] = "outside the runner; see docs/REFACTOR_LOG.md"
    entry["env"] = info
    entry["captured"] = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest["cases"][case] = entry
    R.MANIFEST.write_text(json.dumps(manifest_all, indent=1, sort_keys=True) + "\n")
    print(f"registered {case}: {len(rels)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
