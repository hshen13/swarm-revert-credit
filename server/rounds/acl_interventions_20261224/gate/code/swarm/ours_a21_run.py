"""GPU entry points for the registered Amendment 21 measurements."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import replace
from itertools import groupby, zip_longest
from shutil import rmtree
from time import monotonic

from . import ours_a21 as law
from .ours_a12 import resident_engine, select_adapter
from .ours_a13 import evaluate_rows
from .ours_a13_relay import is_answerer
from .ours_a13_report import response_quality
from .ours_a15 import relay_breakdown
from .ours_a16 import PROCESSOR, factual_cases
from .ours_a17 import continue_board
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import compact, read, source
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

REPEATABILITY = ROOT / "results/train_a18" / law.QWEN / "repeatability.json"
ADAPTER = ROOT / "adapters/train_a15" / law.QWEN / "P/update_8"


def next_wave_readers(item, row, wave, calls, *, adapter):
    branch = continue_board(item, row, wave)
    recorded = [call for call in calls if call["action"].startswith(f"wave:{wave + 1}:reader:")]
    try:
        requests = next(branch)
        if is_answerer(requests[0]):
            first = calls[0]
            assert (requests[0].action, requests[0].seed) == (first["action"], first["seed"])
            requests = branch.send([first])
        readers = [request for request in requests if request.action.startswith(f"wave:{wave + 1}:reader:")]
        rebuilt = [(query.action, query.seed, query.cap, query.temperature) for query in readers]
        saved = [(call["action"], call["seed"], call["cap"], call["temperature"]) for call in recorded]
        assert rebuilt == saved, (row["episode"], wave, rebuilt, saved)
        return [(replace(query, adapter=adapter), wave) for query in readers]
    except StopIteration:
        assert not recorded
        return []
    finally:
        branch.close()


def noise_inputs():
    repeat = read(REPEATABILITY)
    cases = factual_cases()
    by_id = {item.id: (item, read(path)) for item, path in cases}
    inputs = [source(REPEATABILITY), *(source(path) for _, path in cases)]
    # Each evaluator record ends in its own group of alias scoring calls.
    groups = [list(calls) for alias, calls in groupby(repeat["calls"], lambda call: ":alias:" in call["action"])
              if not alias]
    entries = repeat["pairs"]
    assert len(groups) == 2 * len(entries) == 40
    by_first_call = defaultdict(deque)
    for group in groups[:len(entries)]:
        by_first_call[group[0]["action"], group[0]["seed"]].append(group)
    requested = []
    positions = []
    for pair in entries:
        item, row = by_id[pair["problem"]]
        branch = continue_board(item, row, pair["wave"])
        first = next(branch)[0]
        branch.close()
        calls = by_first_call[first.action, first.seed].popleft()
        batch = next_wave_readers(item, row, pair["wave"], calls, adapter=True)
        positions.append({"source": "repeatability", "episode": row["episode"], "wave": pair["wave"],
                          "requests": len(batch)})
        requested.extend(batch)

    if len(requested) < 100:
        folder = ROOT / "results/train_a18" / law.QWEN / "F/update_1"
        rollout = folder / "rollout.json"
        rows = {row["episode"]: row for row in read(rollout)["rows"]}
        items = {item.id: item for item in law.stage_d.train_items(dict.fromkeys(r["problem"] for r in rows.values()))}
        inputs.extend((source(rollout), source(ROOT / "data/musique/train.jsonl")))
        for path in sorted((folder / "branches").glob("*.json")):
            if len(requested) >= 100:
                break
            inputs.append(source(path))
            for saved in read(path)["factual_evals"]:
                row = rows[saved["episode"]]
                batch = next_wave_readers(items[row["problem"]], row, saved["wave"], saved["calls"], adapter=False)
                positions.append({"source": path.name, "episode": row["episode"], "wave": saved["wave"],
                                  "requests": len(batch)})
                requested.extend(batch)
                if len(requested) >= 100:
                    break
    assert len(requested) >= 100
    assert len({(query.episode, query.action) for query, _ in requested}) == len(requested)
    unrelated = []
    for item in [task for task in law.stage_d.problems() if task.id not in by_id][:2]:
        task = item.policy_input()
        for slot, hand in enumerate(task.policy_evidence_indices(law.stage_d.WIDTH)):
            request = law.reader_request(task, f"A21-noise:{item.id}", 1, slot,
                                         law.render_share(task, hand, (), prime=True), ())
            unrelated.append(replace(request, temperature=0.0))
    assert len(unrelated) == 32
    return requested, unrelated, inputs, positions


def noise():
    path = law.OUT / "A.json"
    if path.is_file():
        return
    tagged, extras, inputs, positions = noise_inputs()
    requests = [request for request, _ in tagged]
    adapter = qwen_serving_adapter(ADAPTER)
    engine = None
    try:
        engine = resident_engine(law.QWEN, logits_processors=[PROCESSOR], async_scheduling=False)
        select_adapter(engine, adapter, 8)
        begun = monotonic()
        first = engine.generate(requests)
        reversed_order = [(request, i) for i, request in reversed(list(enumerate(requests)))]
        mixed = [entry for pair in zip_longest(reversed_order, ((request, None) for request in extras))
                 for entry in pair if entry is not None]
        assert engine.reset_cache()
        second = engine.generate([request for request, _ in mixed])
        matched = {index: call for (_, index), call in zip(mixed, second, strict=True) if index is not None}
        rows = []
        for index, ((request, wave), a) in enumerate(zip(tagged, first, strict=True)):
            b = matched[index]
            rows.append({"problem": request.problem, "episode": request.episode, "board_wave": wave,
                         "action": request.action, "first": compact(a),
                         "second": compact(b), "text_identical": a["text"] == b["text"],
                         "value_changed": law.value_text(a["text"]) != law.value_text(b["text"])})
        elapsed = monotonic() - begun
        write_json(path, {"pairs": rows, "positions": positions,
                          "saved_board_positions": sum(row["source"] == "repeatability" for row in positions),
                          "boards_with_requests": sum(bool(row["requests"]) for row in positions),
                          "mixed_unrelated": [compact(call) for (_, index), call in zip(mixed, second, strict=True)
                                              if index is None],
                          "pair_count": len(rows), "text_identical": sum(row["text_identical"] for row in rows),
                          "value_changed": sum(row["value_changed"] for row in rows),
                          "passed": 20 * sum(not row["text_identical"] for row in rows) <= len(rows),
                          "gpu_seconds": elapsed, "wall_seconds": elapsed, "load_seconds": engine.load_seconds,
                          "inference_stack": engine.stack, "inputs": [*inputs,
                              *(source(ADAPTER / name) for name in ("adapter_config.json", "adapter_model.safetensors")),
                              source(ROOT / "data/musique/dev.jsonl"), source(law.AMENDMENT)]})
    finally:
        if engine is not None:
            engine.close()
        rmtree(adapter, ignore_errors=True)


def closed():
    path = law.OUT / "C.json"
    if path.is_file():
        return
    from .ours_a21_response import STEPS, TEST, cell_path

    assert all(cell_path(est, steps).is_file() for est in TEST for steps in STEPS)
    folder = law.OUT / "C"
    items = law.stage_d.problems()
    engine = resident_engine(law.QWEN)
    try:
        summary = evaluate_rows(engine, folder, items, closed=True)
    finally:
        engine.close()
    rows = [read(law.row_file(folder, item)) for item in items]
    gold = dict(law.annotations({item.id for item in items}))
    outputs = Counter(dict.fromkeys(("exact", "sentence", "echo", "other", "NONE"), 0))
    synchronous_em = 0
    for row, item in zip(rows, items, strict=True):
        board = row["waves"][-1]["board"]
        synchronous_em += bool(row["em"] and law.aliases_on_board(item.answers, board))
        hands = item.policy_input().policy_evidence_indices(row["share_count"])
        for wave, write in law.stage_d.reader_writes(row):
            if wave["wave"] == 1:
                continue
            aliases = {alias for hop in gold[item.id] if hop["paragraph"] in hands[write["share"]]
                       for alias in hop["aliases"]}
            text = write["call"]["text"].strip()
            value = law.qa_normalize(law.value_text(text))
            triggers = {law.qa_normalize(trigger) for trigger in write["triggers"]}
            if text == "NONE":
                kind = "NONE"
            elif value in aliases:
                kind = "exact"
            elif value and any(alias in value for alias in aliases):
                kind = "sentence"
            elif value and value in triggers:
                kind = "echo"
            else:
                kind = "other"
            outputs[kind] += 1
    em = sum(row["em"] for row in rows)
    write_json(path, {**summary, "inputs": [*summary["inputs"], source(folder / "summary.json"),
                                           source(law.AMENDMENT), source(ROOT / "data/musique/dev.jsonl")],
                      "em_count": em, "j_sync": synchronous_em,
                      "woken_outputs": dict(outputs), "quality": response_quality(rows),
                      "relay": relay_breakdown(rows, items, gold),
                      "passed": abs(em - 17) <= 5 and abs(synchronous_em - 9) <= 5})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", choices=("A", "prepare", "B-fit", "seal", "B-test", "C", "A-remaining", "B-remaining"))
    args = parser.parse_args()
    if args.measurement == "A":
        noise()
    elif args.measurement == "C":
        closed()
    elif args.measurement.endswith("-remaining"):
        phase = args.measurement[0]
        used = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in
                   gpu_holds(ROOT / "logs", f"a21_{phase}*.log"))
        print(max(0, (720 if phase == "A" else 10800) - used - 20), flush=True)
    else:
        from . import ours_a21_response as response

        if args.measurement == "seal":
            print(response.seal()["sha256"], flush=True)
        elif args.measurement == "prepare":
            print(response.prepare_probes(), flush=True)
        else:
            response.run(args.measurement)


if __name__ == "__main__":
    guarded(main)
