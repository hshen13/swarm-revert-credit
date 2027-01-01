"""Offline checks for the shared whiteboard experiments. See README.md for scope."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
RELEASE = "ce3f8e364654c017b610dfccc314118ab53af889506c8019f5a7f59f1d7290cf"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
           TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
           PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")


def run(script, *args):
    print(f"\nRunning {script.name}", flush=True)
    subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                   cwd=script.parent, check=True, env=ENV)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--software", type=Path, help="original software ZIP from the submission")
    parser.add_argument("--output", type=Path, help="new directory for numerical tables")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions (omit -O and unset PYTHONOPTIMIZE).")
    if sys.version_info < (3, 10):
        parser.error("Python 3.10 or newer is required.")
    if args.output and not args.software:
        parser.error("--output requires --software.")
    if args.output and args.output.exists():
        parser.error("Choose a new output directory.")
    if args.software:
        args.software = args.software.resolve()
        if not args.software.is_file() or sha256(args.software.read_bytes()).hexdigest() != RELEASE:
            parser.error("Expected the original, unmodified software ZIP. See README.md for the digest.")
        try:
            import numpy
        except ImportError:
            parser.error("Install the numerical dependencies in requirements.txt.")
        print("NumPy", numpy.__version__, flush=True)

    for test in ["checks/check_math.py", "extend46/audit63/test_depth63.py",
                 "extend46/method64/check_replay.py", "extend46/allocation/learn/test_fit.py"]:
        run(EXP / test)
    print("\nPASS. Graph, credit and synthetic relay checks.", flush=True)
    if not args.software:
        print("Use --software PATH.zip to reproduce the data-dependent analyses.")
        return

    with tempfile.TemporaryDirectory() as tmp, ZipFile(args.software) as z:
        dest = Path(tmp)
        names = [n for n in z.namelist() if n.endswith((".py", ".sh"))]
        if len(names) != 213:
            raise RuntimeError("Unexpected code inventory.")
        for name in names:
            if (EXP / "analysis" / name).read_bytes() != z.read(name):
                raise RuntimeError(f"Source differs from the submitted version: {name}")
        print("Verified all 213 submitted Python and shell files.", flush=True)
        z.extractall(dest)
        opts = ["--output", args.output.resolve()] if args.output else []
        run(dest / "reproduce.py", "--all", *opts)
        pooled = [(args.output / "pooled.json").resolve()] if args.output else []
        run(EXP / "checks/check_pooled.py", args.software, *pooled)


if __name__ == "__main__":
    main()
