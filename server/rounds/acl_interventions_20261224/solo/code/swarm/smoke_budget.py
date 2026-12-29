"""Summarize stage 0 GPU occupancy from the shared lock's timestamps."""
from datetime import datetime
import re

from .runtime import ROOT

LOCK_EVENT = re.compile(r"^\[gpu_run (\S+)\] (start:|done rc=\d+:|interrupted by container restart:)")
LIMIT_SECONDS = 10 * 3600


def gpu_holds(logs, pattern="smoke_*.log"):
    for path in sorted(logs.glob(pattern)):
        if pattern == "smoke_*.log" and path.name.startswith(("smoke_part2_", "smoke_v2_", "smoke_v4_")):
            continue
        start = None
        with path.open() as stream:
            for line in stream:
                event = LOCK_EVENT.match(line)
                if event is None:
                    continue
                timestamp = datetime.fromisoformat(event[1].replace("Z", "+00:00"))
                if event[2] == "start:":
                    start = timestamp
                elif start is not None:
                    yield path, start, timestamp
                    start = None


def remaining_seconds():
    holds = gpu_holds(ROOT / "logs")
    # Each duration uses whole-second timestamps. Reserve a second per hold
    # and allow the next timeout its 15-second cleanup period.
    used = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds)
    return max(0, LIMIT_SECONDS - used - 16)


if __name__ == "__main__":
    print(remaining_seconds())
