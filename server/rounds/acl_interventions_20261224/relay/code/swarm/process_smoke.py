"""Exercise process cleanup under the locked stage 0 launcher."""
import argparse
import os
import signal
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic

from .runtime import MODELS, ROOT, guarded, write_json


def compute_pids():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True,
    )
    return {int(row) for row in output.splitlines() if row.strip()}


def group_members(group):
    output = subprocess.check_output(["ps", "-eo", "pid=,pgid="], text=True)
    return [int(pid) for pid, pgid in map(str.split, output.splitlines()) if int(pgid) == group]


def crash_with_engine(model):
    from .engine import Request
    from .runtime import SEED
    from .smoke import qualified_engine

    engine = qualified_engine(model, prefix_cache=True, max_context=16384)
    engine.generate([Request("process-smoke", "process-smoke", "warmup", "What is two plus two?", SEED, 16)])
    print("Forced crash after vLLM startup", flush=True)
    raise RuntimeError("forced process smoke crash")


def probe(model, case, limit, expected):
    baseline = compute_pids()
    start = monotonic()
    command = ["timeout", "-k", "15s", limit, sys.executable, "-u", "-m", "swarm.process_smoke",
               model, "--child", case]
    with TemporaryFile(mode="w+t", dir=ROOT / "logs") as log:
        with subprocess.Popen(command, start_new_session=True, stdout=log, stderr=subprocess.STDOUT) as process:
            process.wait()
        log.seek(0)
        output = log.read()
    print(output, end="", flush=True)
    remaining = group_members(process.pid)
    remaining_gpu = sorted(compute_pids() - baseline)
    marker = "Forced crash after vLLM startup" if case == "crash" else "Waiting for timeout"
    return {"case": case, "returncode": process.returncode, "expected_returncode": expected,
            "wall_seconds": monotonic() - start, "process_group": process.pid,
            "remaining_pids": remaining, "remaining_compute_pids": remaining_gpu,
            "passed": process.returncode == expected and marker in output and not remaining and not remaining_gpu}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--child", choices=("crash", "timeout"))
    args = parser.parse_args()
    if args.child == "crash":
        crash_with_engine(args.model)
    if args.child == "timeout":
        print(f"Waiting for timeout, PID {os.getpid()}", flush=True)
        signal.pause()
        raise AssertionError("Timeout did not interrupt the child")
    assert (ROOT / "results/preflight" / f"{args.model}.json").is_file()
    rows = [probe(args.model, "crash", "15m", 1), probe(args.model, "timeout", "3s", 124)]
    write_json(ROOT / "results/smoke/process" / f"{args.model}.json", rows)
    if not all(row["passed"] for row in rows):
        raise RuntimeError("Process smoke failed")


if __name__ == "__main__":
    guarded(main)
