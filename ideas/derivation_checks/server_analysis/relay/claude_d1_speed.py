"""Read-only (CPU): where the time goes, one agent (three saved settings) against the stage-D1 swarm readouts.
Per task: wall seconds; for the swarm, per wave: reader count, prompt/cached tokens, longest output, time to first
token of the slowest reader, decoding of the slowest reader, answerer call. Same 50 development items."""
import json, statistics as st, sys
from pathlib import Path

RES = Path("/workspace/arr_swarm/results")


def load(d):
    return [json.loads(p.read_text()) for p in sorted(Path(d).glob("musique_*.json"))]


def ct(c):
    return {"pt": c["prompt_tokens"], "ct": c["cached_prompt_tokens"] or 0, "dt": c["completion_tokens"],
            "prefill": c["first_token_time"] - c["sequence_start"], "decode": c["last_token_time"] - c["first_token_time"],
            "queue": c["sequence_start"] - c["start"]}


def m(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


print("ONE AGENT (smoke_v3, same 50 items)")
for d in ["default", "no_thinking", "long_thinking"]:
    R = load(RES / "smoke_v3/qwen35_9b" / d)
    C = [ct(r["call"]) for r in R if r.get("call") and r["call"].get("first_token_time")]
    print(f"  {d:14s} n {len(R)}  EM {sum(r['em'] for r in R):.0f}/50  sec mean {m(r.get('seconds') for r in R):.2f}"
          f" median {st.median([r['seconds'] for r in R if r.get('seconds') is not None]):.2f}"
          f"  cap {R[0]['call'].get('cap')} thinking {R[0]['call'].get('thinking')}"
          f"  prompt {m(c['pt'] for c in C):.0f} tok, prefill {m(c['prefill'] for c in C):.3f} s,"
          f" output {m(c['dt'] for c in C):.0f} tok, decode {m(c['decode'] for c in C):.2f} s")

BASE = RES / "train_a13/qwen35_9b"
for ro in sys.argv[1:] or ["D0/a", "D0/b", "O/evaluation_4/ungated", "OA/evaluation_4/ungated"]:
    R = load(BASE / ro)
    nw = [len(r["waves"]) for r in R]
    print(f"SWARM {ro}: EM {sum(r['em'] for r in R):.0f}/50  sec mean {m(r['seconds'] for r in R):.3f} median {st.median(r['seconds'] for r in R):.3f}"
          f"  engine sec {m(r.get('engine_seconds') for r in R):.3f}  waves mean {st.mean(nw):.2f} dist {sorted(set(nw))}")
    tot_pt, tot_dt, tot_ans_pt = [], [], []
    for i in range(4):
        ws = [r["waves"][i] for r in R if len(r["waves"]) > i]
        if not ws:
            break
        rd = [[ct(x["call"]) for x in (w["readers"] or []) if x.get("call") and x["call"].get("first_token_time")] for w in ws]
        nrd = [len(x) for x in rd]
        wall = [w["engine_end"] - w["start"] for w in ws]
        an = [ct(w["answerer"]) for w in ws if w.get("answerer") and w["answerer"].get("first_token_time")]
        line = (f"  wave {i+1}: tasks {len(ws)}  wall {m(wall):.3f} s  readers {m(nrd):.1f}")
        if any(nrd):
            line += (f"  reader prompt/task {m(sum(c['pt'] for c in x) for x in rd):.0f} tok (cached {m(sum(c['ct'] for c in x) for x in rd):.0f})"
                     f"  longest output {m(max((c['dt'] for c in x), default=0) for x in rd if x):.1f} tok"
                     f"  slowest first token {m(max((c['queue'] + c['prefill'] for c in x), default=0) for x in rd if x):.3f} s"
                     f"  slowest decode {m(max((c['decode'] for c in x), default=0) for x in rd if x):.3f} s")
        if an:
            line += (f"\n          answerer calls {len(an)}: prompt {m(c['pt'] for c in an):.0f} tok, first token {m(c['queue'] + c['prefill'] for c in an):.3f} s,"
                     f" output {m(c['dt'] for c in an):.1f} tok, decode {m(c['decode'] for c in an):.3f} s")
        print(line)
    pt = [sum(sum(x["call"]["prompt_tokens"] for x in (w["readers"] or []) if x.get("call")) +
              ((w.get("answerer") or {}).get("prompt_tokens") or 0) for w in r["waves"]) for r in R]
    dt = [sum(sum(x["call"]["completion_tokens"] for x in (w["readers"] or []) if x.get("call")) +
              ((w.get("answerer") or {}).get("completion_tokens") or 0) for w in r["waves"]) for r in R]
    print(f"  per task: prompt tokens {st.mean(pt):.0f}, generated tokens (all agents) {st.mean(dt):.0f}")
