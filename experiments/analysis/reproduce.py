"""Verify the extracted release, run CPU analyses, and rebuild the result tables."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CROSS = ROOT / "cross"

def verify_files():
    seen = set()
    for row in (ROOT / "RELEASE-SHA256SUMS").read_text("utf8").splitlines():
        expected, name = row.split("  ", 1)
        p = ROOT / name
        assert p.resolve() == p and p.is_relative_to(ROOT) and name not in seen
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, name
        seen.add(name)
    print(f"Verified {len(seen)} distributed files.", flush=True)

def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new directory for CSV and LaTeX tables")
    parser.add_argument("--all", action="store_true", help="also run earlier offline studies")
    args = parser.parse_args()
    verify_files()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONHASHSEED="0",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def run(script, *args):
        print("Running",script,flush=True)
        subprocess.run([sys.executable, "-B", script, *args], cwd=ROOT, env=env, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        dest = args.output.resolve() if args.output else Path(tmp) / "tables"
        dest.mkdir(parents=True,exist_ok=False)
        run("cross/checks.py",dest)
        run("cross/qa/print_tables.py",dest)
        run("cross/qa/test_stats.py")
        run("cross/qa/qa36/test_compare.py")
        run("cross/stage.py",Path(tmp)/"jobs")
        if args.all:
            for s in ["matched/test_selection.py","matched/test_analysis.py","matched/verify.py",
                      "posthoc/verify_posthoc.py","verify_extension.py","verify_memory.py"]:
                run(s)
            run("matched/tables.py",dest/"matched")
        verify_files()
        print("PASS. All requested CPU checks finished.")
        if args.output:
            print("Results written to",dest)
if __name__ == "__main__":
    main()
