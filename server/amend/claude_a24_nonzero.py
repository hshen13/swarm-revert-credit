import json, sys, collections
from pathlib import Path
base = Path(sys.argv[1])
for u in range(1, 9):
    p = base / f"update_{u}"
    if not (p / "advantages.json").exists():
        continue
    d = json.load(open(p / "advantages.json"))["outputs"]
    w = [e for e in d if e.get("wave") == 1]
    o = [e for e in d if e.get("wave") != 1]
    s = json.load(open(p / "summary.json"))
    steps = s["optimizer_step"]["optimizer_steps"]
    zero_steps = sum(1 for x in steps if x["gradient_norm"] == 0)
    r = json.load(open(p / "rollout.json"))
    rows = r["rows"] if isinstance(r, dict) and "rows" in r else r
    try:
        em = [row["em"] for row in rows]
        byp = collections.defaultdict(list)
        for row in rows:
            byp[row["problem"]].append(row["em"])
        const = sum(1 for v in byp.values() if len(set(v)) == 1)
        emtxt = f"rollout EM {sum(em)}/{len(em)}, problems with constant EM {const}/{len(byp)}"
    except Exception as ex:
        emtxt = f"rollout parse: {type(ex).__name__} {list(r)[:5] if isinstance(r, dict) else type(r)}"
    print(u, "all", len(d), sum(e["advantage"] != 0 for e in d), "| w1", len(w), sum(e["advantage"] != 0 for e in w),
          "| later", len(o), sum(e["advantage"] != 0 for e in o), "| zero-grad steps", zero_steps, "/", len(steps), "|", emtxt)
