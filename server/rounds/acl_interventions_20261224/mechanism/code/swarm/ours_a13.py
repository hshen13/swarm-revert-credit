"""Stage D0 rollout collection and Amendment 13 development readouts."""

import argparse
from collections import Counter
from statistics import mean

from . import ours_v4_train as stage_c
from .information import Bootstrap
from .ours_a13_credit import relay_roles
from .ours_a13_relay import run_item
from .ours_v3 import read, source
from .ours_v4_report import POSITIONS, aggregate_audit, audit_task, fraction, scores, timing
from .ours_v4_stage_a import ANNOTATION, annotations, hop_fact
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds
from .tasks import load_problems

OUT = ROOT / "results/train_a13"
PRIOR = ROOT / "results/train_a12_restart"
PRIOR_ADAPTERS = ROOT / "adapters/train_a12_restart"
QWEN, GEMMA = stage_c.BASES
BUDGET = {QWEN: 43200, GEMMA: 28800}
D0_CELLS = {QWEN: ("a", "b", "c"), GEMMA: ("a",)}
ARMS = {QWEN: ("O", "OA", "GT", "MC", "MX", "SF"), GEMMA: ("O", "GT", "SF")}
TOKEN_FIELDS = ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")


def used_seconds(base):
    return sum(int((stop - start).total_seconds()) + 1 for _, start, stop in
               gpu_holds(ROOT / "logs", f"train_a13_{base}_*.log"))


def row_file(folder, item):
    return folder / f"{item.id.replace(':', '_')}.json"


def relay_metrics(rows, items, gold, audits, allocations, roles):
    chain_total, chain_right, none_owner, hop_count = Counter(), Counter(), Counter(), Counter()
    none_by_position, none_right_by_position = Counter(), Counter()
    none_total = none_right = 0
    for row, item, hands, role in zip(rows, items, allocations, roles, strict=True):
        none, credited = role.none, role.credited
        owners = {p: slot for slot, hand in enumerate(hands) for p in hand}
        board = row["waves"][-1]["board"]
        hops = gold[item.id]
        supporting_readers = {owners[h["paragraph"]] for h in hops}
        sampled = {write["reader"] for _, write in stage_c.reader_writes(row)}
        sampled_none = none & sampled
        none_total += len(sampled_none)
        none_right += len(sampled_none - supporting_readers)
        for hop in hops:
            pos = hop["position"]
            owner = owners[hop["paragraph"]]
            hop_count[pos] += owner in sampled
            none_owner[pos] += owner in sampled and owner in none
        for pos in POSITIONS:
            positional_hops = [hop for hop in hops if hop["position"] == pos]
            if positional_hops:
                positional_owners = {owners[hop["paragraph"]] for hop in positional_hops}
                none_by_position[pos] += len(sampled_none)
                none_right_by_position[pos] += len(sampled_none - positional_owners)
                chain_total[pos] += sum(board[i]["reader"] in positional_owners for i in credited)
                chain_right[pos] += sum(any(hop_fact(board[i], hop) for hop in positional_hops) for i in credited)
        chain_total["all"] += len(credited)
        chain_right["all"] += sum(any(hop_fact(board[i], h) for h in hops) for i in credited)
    without_last = [audit for audit in audits if not audit["last_in_wave1"]]
    return {
        "relay_fill": fraction(sum(audit["last_on_board"] for audit in without_last), len(without_last)),
        "frontier_per_wave": {
            str(n): {
                "mean_all_tasks": mean(sizes),
                "mean_when_run": mean(ran) if (ran := [x for x in sizes if x > 0]) else None,
                "tasks_run": len(ran),
            }
            for n in range(1, 5)
            if (sizes := [sum(len(w["readers"]) for w in row["waves"] if w["wave"] == n) for row in rows])
        },
        "answerer_calls_per_task": mean(sum(bool(w["answerer"]) for w in row["waves"]) for row in rows),
        "posted_cards_per_task": mean(audit["posted"] for audit in audits),
        "credited_chain_precision": {p: fraction(chain_right[p], chain_total[p]) for p in (*POSITIONS, "all")},
        "none_role_precision": fraction(none_right, none_total),
        "none_role_precision_by_position": {p: fraction(none_right_by_position[p], none_by_position[p])
                                            for p in POSITIONS},
        "none_role_supporting_readers": {p: fraction(none_owner[p], hop_count[p]) for p in POSITIONS},
    }


def hotpot_holder_counts(rows, items):
    by_id = {item.id: item for item in items}
    labels = {item.id: {item.evidence[index].partition("\n")[0] for index in item.supporting}
              for split in {item.split for item in items} for item in load_problems(stage_c.HOTPOT, split)
              if item.id in by_id}
    counts = Counter()
    for row in rows:
        item = by_id[row["problem"]]
        hands = item.policy_input().policy_evidence_indices(row["share_count"])
        holders = {slot for slot, hand in enumerate(hands) if any(
            item.evidence[index].partition("\n")[0] in labels[item.id] for index in hand)}
        for wave in row["waves"][1:]:
            for write in wave["readers"]:
                if write.get("triggers") and write["reader"] in holders:
                    counts["woken_holder_outputs"] += 1
                    counts["woken_holder_posts"] += int(write["posted"])
    return {key: counts[key] for key in ("woken_holder_outputs", "woken_holder_posts")}


def evaluate_rows(engine, folder, items, *, benchmark=stage_c.MUSIQUE, serial_control=False, gate=None, record_ids=False,
                  gate_threshold=None, adapter_source=None, train_answerer=False, triggered_relay=False,
                  closed=False, wave1_only=False, block_size=10, after_block=None, final_seeds=None):
    if benchmark == "browsecomp_plus" and not folder.resolve().is_relative_to(ROOT / "data/browsecomp_plus"):
        raise ValueError("BrowseComp-Plus raw evaluation rows must stay in data/browsecomp_plus")
    path = folder / "summary.json"
    if path.is_file():
        return read(path)
    assert engine.reset_cache()
    paths = [row_file(folder, item) for item in items]
    for index, (item, saved) in enumerate(zip(items, paths, strict=True), 1):
        if not saved.is_file():
            seed = None if final_seeds is None else final_seeds[item.id]
            write_json(saved, run_item(engine, item, stage_c.WIDTH, serial_control=serial_control,
                                       gate=gate, record_ids=record_ids, train_answerer=train_answerer,
                                       triggered_relay=triggered_relay, closed=closed, wave1_only=wave1_only,
                                       answerer_seed=(lambda *_: seed) if seed is not None else None))
        if after_block and (index % block_size == 0 or index == len(paths)):
            after_block(index, items[index - (index % block_size or block_size):index])
    rows = [read(saved) for saved in paths]
    by_id = {item.id: item for item in items}
    calls = [call for row in rows for call in stage_c.all_calls(row)]
    tokens = {key: sum(call[key] for call in calls) for key in TOKEN_FIELDS}
    if benchmark != stage_c.MUSIQUE:
        summary = {
            "benchmark": benchmark, "tasks": len(rows), "accuracy": scores(rows, Bootstrap.create(by_id)),
            "parsable": fraction(sum(row["parsable"] for row in rows), len(rows)), "timing": timing(rows),
            "stage_d_metrics": {"tokens_per_task": {key: count / len(rows) for key, count in tokens.items()},
                                "posted_cards_per_task": mean(len(row["waves"][-1]["board"]) for row in rows)},
            **tokens, "cut_calls": fraction(sum(call["finish"] == "length" for call in calls), len(calls)),
            "gpu_seconds": sum(row["engine_seconds"] for row in rows), "load_seconds": engine.load_seconds,
            "inference_stack": engine.stack, "adapter_source": adapter_source,
            "inputs": [source(saved) for saved in paths],
        }
        if benchmark == stage_c.HOTPOT:
            summary["supporting_title_holders"] = hotpot_holder_counts(rows, items)
        write_json(path, summary)
        return summary
    gold = dict(annotations(set(by_id)))
    policies = [item.policy_input() for item in items]
    allocations = [task.policy_evidence_indices(row["share_count"])
                   for row, task in zip(rows, policies, strict=True)]
    roles = [relay_roles(item, task, hands, row["waves"][-1]["board"])
             for row, item, task, hands in zip(rows, items, policies, allocations, strict=True)]
    audits = [audit_task(row, item, gold[item.id], verified=role.credited)
              for row, item, role in zip(rows, items, roles, strict=True)]
    summary = {
        "tasks": len(rows), "accuracy": scores(rows, Bootstrap.create(by_id)),
        "parsable": fraction(sum(row["parsable"] for row in rows), len(rows)),
        "audit": aggregate_audit(rows, audits), "timing": timing(rows),
        "hop_fact_share": fraction(sum(audit["board_hop_facts"] for audit in audits),
                                   sum(audit["posted"] for audit in audits)),
        "stage_d_metrics": {**relay_metrics(rows, items, gold, audits, allocations, roles),
                            "tokens_per_task": {key: count / len(rows) for key, count in tokens.items()}},
        **tokens,
        "gpu_seconds": sum(row["engine_seconds"] for row in rows),
        "load_seconds": engine.load_seconds, "inference_stack": engine.stack,
        "gate_threshold": gate_threshold, "adapter_source": adapter_source,
        "inputs": [source(saved) for saved in paths], "annotation": source(ANNOTATION),
    }
    write_json(path, summary)
    return summary


def d0(base):
    from .ours_a12 import resident_engine, select_adapter
    from .ours_a42 import qwen_serving_adapter

    dest = OUT / base / "D0"
    cells = D0_CELLS[base]
    if all((dest / name / "summary.json").is_file() for name in cells):
        return
    engine = resident_engine(base)
    try:
        items = stage_c.problems()
        adapter_source = None
        for name in cells:
            folder = dest / name
            if (folder / "summary.json").is_file():
                continue
            if name != "a" and engine.lora is None:
                adapter = PRIOR_ADAPTERS / base / "O/update_4"
                serving = qwen_serving_adapter(adapter)
                select_adapter(engine, serving, 4)
                adapter_source = source(serving / "adapter_model.safetensors")
            summary = evaluate_rows(engine, folder, items, serial_control=name == "c", record_ids=name == "a",
                                    adapter_source=adapter_source)
            print(f"D0 {base} {name}: EM {summary['accuracy']['em']['mean']:.3f}, "
                  f"mean task seconds {summary['timing']['task']['mean']:.3f}", flush=True)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("d0", "remaining"))
    parser.add_argument("base", choices=stage_c.BASES)
    args = parser.parse_args()
    if args.action == "remaining":
        print(max(0, BUDGET[args.base] - used_seconds(args.base) - 16))
    else:
        d0(args.base)


if __name__ == "__main__":
    guarded(main)
