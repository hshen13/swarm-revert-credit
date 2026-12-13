"""Read-only. Engine speed per folder, WAVE 1 ONLY (identical prompts across arms): wall seconds of each wave-1 reader batch, and mean seconds per decode step
(wave span / max completion tokens in the wave). Same tokens but longer spans = slower engine, not longer outputs."""
import json, glob, sys, statistics as st
for folder in sys.argv[1:]:
    fs = sorted(glob.glob(folder + "/musique*.json"))
    spans, per_step, first = [], [], []
    t0 = t1 = None
    for f in fs:
        r = json.load(open(f))
        for w in r["waves"][:1]:
            calls = [x["call"] for x in w["readers"] if x.get("call")]
            if not calls:
                continue
            span = max(c["end"] for c in calls) - min(c["start"] for c in calls)
            mt = max(c["completion_tokens"] for c in calls)
            spans.append(span)
            if mt:
                per_step.append(span / mt)
            first.append(st.mean(c["first_token_time"] - c["start"] for c in calls))
            s = min(c["start"] for c in calls)
            t0 = s if t0 is None else min(t0, s)
            t1 = s if t1 is None else max(t1, s)
    print(f"{folder}\n  waves {len(spans)}  mean wave s {st.mean(spans):.3f}  median s/decode-step {st.median(per_step)*1000:.1f} ms"
          f"  mean time-to-first-token {st.mean(first)*1000:.0f} ms  clock span {(t1 - t0)/60:.1f} min")
