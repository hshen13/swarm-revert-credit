"""Read-only. Engine speed over time inside training rollouts: per update, wave-1 time-to-first-token and
median seconds per decode step (wave-1 prompts are the same kind for every arm). Prints the wall-clock window."""
import json, sys, statistics as st, datetime
from pathlib import Path
for arm_dir in sys.argv[1:]:
    print(arm_dir)
    for u in range(1, 9):
        p = Path(arm_dir) / f"update_{u}" / "rollout.json"
        if not p.exists():
            continue
        rows = json.load(open(p))["rows"]
        ttft, step = [], []
        for r in rows:
            w = r["waves"][0]
            calls = [x["call"] for x in w["readers"] if x.get("call")]
            if not calls:
                continue
            ttft.append(st.mean(c["first_token_time"] - c["start"] for c in calls))
            mt = max(c["completion_tokens"] for c in calls)
            span = max(c["end"] for c in calls) - min(c["start"] for c in calls)
            if mt:
                step.append(span / mt)
        mtime = datetime.datetime.utcfromtimestamp(p.stat().st_mtime).strftime("%H:%M")
        print(f"  u{u} (rollout saved {mtime}Z)  wave-1 TTFT {st.mean(ttft)*1000:.0f} ms  s/decode-step {st.median(step)*1000:.1f} ms  rows {len(rows)}")
