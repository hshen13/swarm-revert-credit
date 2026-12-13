"""Read-only (CPU). For dev readouts: among runs, is a gold alias verbatim (normalized) a card value on the final
board? Split EM=1 / EM=0. Also: is the answer contained in some card value only as part of a longer value (sentence)?
Gives the EM an extractive answerer (answer must equal a board value) would keep at the start, if it picked right."""
import json, sys, collections
from pathlib import Path
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize as N

items = {i.id: i for i in problems()}
def aliases(it):
    al = getattr(it, "aliases", None) or getattr(it, "answers", None) or [getattr(it, "answer", "")]
    if isinstance(al, str): al = [al]
    return {N(a) for a in al if a}
for ro in sys.argv[1:]:
    c = collections.Counter(); seen = set()
    for p in sorted(Path(ro).glob("musique_*.json")):
        r = json.loads(p.read_text())
        if r["problem"] in seen: continue
        seen.add(r["problem"]); al = aliases(items[r["problem"]])
        vals = [N(cd["value"]) for cd in r["waves"][-1]["board"]]
        verb = any(v in al for v in vals); inside = (not verb) and any(a and a in v for v in vals for a in al)
        em = bool(r["em"]); c["runs"] += 1; c["EM"] += em
        c[f"EM={int(em)} verbatim"] += verb; c[f"EM={int(em)} only inside longer value"] += inside
        c[f"EM={int(em)} not on board"] += (not verb and not inside)
    print(ro.split("results/")[-1], json.dumps(dict(sorted(c.items()))))
