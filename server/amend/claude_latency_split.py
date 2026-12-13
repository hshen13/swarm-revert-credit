"""Read-only. Where does task time go? For each evaluation folder: mean task seconds, waves per task,
time in reader waves vs answerer/final-answerer calls, answerer completion tokens and finish reasons."""
import json, glob, sys, statistics as st, collections
for folder in sys.argv[1:]:
    fs = sorted(glob.glob(folder + "/musique*.json"))
    secs, nw, rd_t, ans_t, ans_tok, fin, rd_max = [], [], [], [], [], collections.Counter(), []
    caps = collections.Counter()
    for f in fs:
        r = json.load(open(f))
        secs.append(r["seconds"])
        nw.append(len(r["waves"]))
        rt = at = 0.0
        for w in r["waves"]:
            calls = [x["call"] for x in w["readers"] if x.get("call")]
            if calls:
                rt += max(c["end"] for c in calls) - min(c["start"] for c in calls)
                rd_max.append(max(c["completion_tokens"] for c in calls))
            for k in ("answerer",):
                a = w.get(k)
                if not isinstance(a, dict):
                    continue
                c = a; k = "final" if w.get("final_answerer") else "mid"
                if "end" in c and "start" in c:
                    at += c["end"] - c["start"]
                    ans_tok.append(c.get("completion_tokens", 0))
                    fin[(k, c.get("finish"))] += 1
                    caps[(k, c.get("cap"))] += 1
        rd_t.append(rt)
        ans_t.append(at)
    q = sorted(secs)
    print(folder)
    print(f"  tasks {len(fs)}  mean s {st.mean(secs):.3f}  median {st.median(secs):.3f}  p90 {q[int(0.9*len(q))-1]:.3f}  max {max(secs):.3f}")
    print(f"  waves/task {st.mean(nw):.2f}  reader-wave s/task {st.mean(rd_t):.3f}  answerer s/task {st.mean(ans_t):.3f}")
    print(f"  answerer completion tokens mean {st.mean(ans_tok) if ans_tok else 0:.1f} max {max(ans_tok) if ans_tok else 0}"
          f"  reader max-tokens-per-wave mean {st.mean(rd_max):.1f}")
    print("  finish", dict(fin), " caps", dict(caps))
    top = sorted(zip(secs, fs))[-3:]
    print("  slowest", [(round(s, 2), f.split('/')[-1][:40]) for s, f in top])
