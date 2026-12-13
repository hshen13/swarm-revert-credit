# Read-only analysis of saved smoke_v2 T1 rollouts: where does the swarm lose on MuSiQue?
# Splits the result into: part attempts right, selection by the probe, merge.
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/workspace/arr_swarm/code")
from swarm import ours_v2_metrics as M  # noqa: E402

ROOT = Path("/workspace/arr_swarm")


def load(base, width):
    path = ROOT / f"results/smoke_v2/protocol/{base}/musique/b{width}/repeat0.json"
    return json.loads(path.read_text())


def run(base, width):
    saved = load(base, width)
    rows = saved["rows"]
    if not rows:
        print(base, width, "no rows")
        return
    print(f"== {base} musique B={width}: {len(rows)} tasks; row keys: {sorted(rows[0].keys())}")
    problems = {p.id: p for p in M.load_problems("musique", "dev")}
    labels = M.qa_gold_labels(rows, problems)

    for row in rows:
        row["Y"] = row["merge"]["em"]
        row["reference_Y"] = row["reference"]["em"]
    y_key = "Y"
    n_att = n_sup = n_right = 0
    by_round = defaultdict(lambda: [0, 0])
    pass_right = [0, 0]
    pass_wrong = [0, 0]
    parts = defaultdict(list)  # (task, position) -> list of (round, sample, s0, kept, right)
    for row, labs in zip(rows, labels):
        for att, (right, has) in zip(row["attempts"], labs):
            n_att += 1
            if not has:
                continue
            n_sup += 1
            n_right += int(right)
            by_round[att["round"]][0] += 1
            by_round[att["round"]][1] += int(right)
            bucket = pass_right if right else pass_wrong
            bucket[0] += 1
            bucket[1] += int(att["s0"] >= 0.5)
            parts[row["problem"], att["position"]].append(
                (att["round"], att["sample"], att["s0"], bool(att["kept"]), bool(right)))
    print(f"attempts {n_att}; on shares holding a hop {n_sup}; right {n_right} ({n_right / n_sup:.3f})")
    for rnd in sorted(by_round):
        a, b = by_round[rnd]
        print(f"  round {rnd}: {b}/{a} = {b / a:.3f}")
    print(f"  raw probe s0 >= 0.5: right attempts {pass_right[1]}/{pass_right[0]} = {pass_right[1] / max(1, pass_right[0]):.3f};"
          f" wrong attempts {pass_wrong[1]}/{pass_wrong[0]} = {pass_wrong[1] / max(1, pass_wrong[0]):.3f}")

    first = kept = oracle = total = 0
    for key, atts in parts.items():
        total += 1
        atts.sort()
        first += int(atts[0][4])
        oracle += int(any(a[4] for a in atts))
        k = [a for a in atts if a[3]]
        kept += int(bool(k) and k[0][4])
    print(f"parts holding a hop: {total}")
    print(f"  first attempt right {first / total:.3f}; kept attempt right {kept / total:.3f}; any attempt right {oracle / total:.3f}")

    # task level
    task_parts = defaultdict(list)
    for (task, pos), atts in parts.items():
        k = [a for a in atts if a[3]]
        task_parts[task].append((bool(k) and k[0][4], any(a[4] for a in atts)))
    if y_key is None:
        print("no Y field in rows; keys of row:", sorted(rows[0].keys()))
        return
    groups = defaultdict(lambda: [0, 0])
    ref = defaultdict(lambda: [0, 0])
    for row in rows:
        tp = task_parts.get(row["problem"], [])
        all_kept = bool(tp) and all(k for k, _ in tp)
        name = "all hop parts kept right" if all_kept else "some hop part kept wrong"
        groups[name][0] += 1
        groups[name][1] += int(row[y_key])
        if "reference_Y" in row:
            ref[name][0] += 1
            ref[name][1] += int(row["reference_Y"])
    for name, (n, s) in groups.items():
        line = f"  {name}: tasks {n}, swarm EM {s}/{n} = {s / max(1, n):.3f}"
        if name in ref:
            line += f"; one-agent EM {ref[name][1]}/{ref[name][0]}"
        print(line)
    hops = defaultdict(int)
    for task, tp in task_parts.items():
        hops[len(tp)] += 1
    print("  shares holding a hop per task:", dict(sorted(hops.items())))


for base in ("qwen35_9b", "gemma4_12b"):
    try:
        run(base, 16)
    except Exception as error:  # report and continue
        print(base, "failed:", repr(error))
