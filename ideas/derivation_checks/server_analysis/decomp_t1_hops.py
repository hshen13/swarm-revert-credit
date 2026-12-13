# Read-only: right-rate of T1 parts by hop index (does a later hop fail because it cannot see the earlier one?),
# and what the merge wrote on tasks where every hop part kept a right card.
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/workspace/arr_swarm/code")
from swarm import ours_v2_metrics as M  # noqa: E402

ROOT = Path("/workspace/arr_swarm")
SHOW = int(sys.argv[1]) if len(sys.argv) > 1 else 0


def gold():
    out = {}
    with (ROOT / "data/raw/musique_dev.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            out[f"musique:{row['id']}"] = row
    return out


GOLD = gold()


def run(base, width=16):
    saved = json.loads((ROOT / f"results/smoke_v2/protocol/{base}/musique/b{width}/repeat0.json").read_text())
    rows = saved["rows"]
    problems = {p.id: p for p in M.load_problems("musique", "dev")}
    labels = M.qa_gold_labels(rows, problems)
    by_hop = defaultdict(lambda: [0, 0, 0])  # hop class -> [first attempts, right, kept right]
    kept_by_hop = defaultdict(lambda: [0, 0])
    shown = 0
    print(f"== {base}")
    for row, labs in zip(rows, labels):
        g = GOLD[row["problem"]]
        hop_of_par = {}
        for i, hop in enumerate(g["question_decomposition"]):
            hop_of_par.setdefault(hop["paragraph_support_idx"], i)
        hands = [h for h in problems[row["problem"]].policy_input().policy_evidence_indices(4) if h]
        n_hops = len(g["question_decomposition"])
        all_right = True
        any_hop = False
        for att, (right, has) in zip(row["attempts"], labs):
            if not has:
                continue
            hops = [hop_of_par[i] for i in hands[att["position"]] if i in hop_of_par]
            first = min(hops)
            cls = "first hop" if first == 0 else ("last hop" if max(hops) == n_hops - 1 else "middle hop")
            if att["round"] == 1 and att["sample"] == 1:
                by_hop[cls][0] += 1
                by_hop[cls][1] += int(right)
            if att["kept"]:
                any_hop = True
                kept_by_hop[cls][0] += 1
                kept_by_hop[cls][1] += int(right)
                all_right &= bool(right)
        if SHOW and any_hop and all_right and row["merge"]["em"] == 0 and shown < SHOW:
            shown += 1
            print("-- task", row["problem"], "| hops", n_hops)
            print("   Q:", g["question"])
            print("   gold:", g["answer"], "| merge:", repr(row["merge"]["answer"])[:120],
                  "| one agent:", repr(row["reference"]["answer"])[:80], "em", row["reference"]["em"])
            for att in row["attempts"]:
                if att["kept"]:
                    print(f"   card {att['position']} (s0 {att['s0']:.2f}):", repr(att["card"])[:230])
    for cls in ("first hop", "middle hop", "last hop"):
        a, b, _ = by_hop[cls]
        k, kr = kept_by_hop[cls]
        if a:
            print(f"  {cls}: first attempt right {b}/{a} = {b / a:.3f}; kept right {kr}/{k} = {kr / max(1, k):.3f}")
    # tokens
    comp = defaultdict(int)
    for row in rows:
        for phase, calls in row["phases"].items():
            for call in calls:
                comp[phase.split(":")[0] if phase.startswith("parts") else phase] += call["completion_tokens"]
    print("  completion tokens per task:", {k: round(v / len(rows), 1) for k, v in comp.items()})
    lens = sorted(call["completion_tokens"] for row in rows for call in row["phases"].get("parts:1", ()))
    print("  part attempt tokens: median", lens[len(lens) // 2], "p90", lens[int(len(lens) * 0.9)], "max", lens[-1])
    ref = sorted(call["completion_tokens"] for row in rows for call in row["phases"].get("reference", ()))
    print("  one-agent tokens: median", ref[len(ref) // 2], "p90", ref[int(len(ref) * 0.9)], "max", ref[-1])


for base in ("qwen35_9b", "gemma4_12b"):
    try:
        run(base)
    except Exception as error:
        import traceback
        traceback.print_exc()
        print(base, "failed:", repr(error))
