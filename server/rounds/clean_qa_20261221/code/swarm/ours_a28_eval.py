"""Amendment 28 T0 teacher gate and T3 held-out timing."""

import argparse
from collections import defaultdict
from math import exp, fsum
from random import Random
from shutil import rmtree
from statistics import mean

from . import ours_a25_eval as a25_eval, ours_a26 as a26
from .information import Bootstrap
from .ours_a12 import resident_engine, select_adapter
from .ours_a13 import QWEN
from .ours_a16 import PROCESSOR
from .ours_a21 import aliases_on_board, tokenize_qwen
from .ours_a23 import TRAIN_GOLD
from .ours_a26_report import compress
from .ours_a28_teacher import NOTE_FILE, OUT, kept_notes, score_pairs, token_log_ratios
from .ours_a28_train import ADAPTERS, ARMS, SINGLE, SWARM
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import read, source
from .ours_v4_stage_a import annotations, hop_fact
from .runtime import guarded, write_json

T0 = OUT / "T0"
T3 = OUT / "T3"
GATE = 0.10
CLASSES = ("Final-hop exact card", "Bridge-exact card", "Duplicate value", "Text longer than 60 characters",
           "NONE from an answer-capable woken reader", "Answerer with an alias on the board")


def candidate_pairs(row, item, tokenizer, note):
    for key, alias, card, call in a26.reader_candidates(row, item, tokenizer):
        yield (key, alias, card, call["within_cap"]), {
            "prompt_ids": call["prompt_ids"], "completion_ids": call["completion_ids"], "note": note}


def classified_calls(row, item, hops, capable):
    for wave, write in a26.a25.stage_d.reader_writes(row):
        call = write["call"]
        card = write["card"] if write["posted"] else None
        classes = []
        if hop_fact(card, hops[-1]):
            classes.append(CLASSES[0])
        if any(hop_fact(card, hop) for hop in hops[:-1]):
            classes.append(CLASSES[1])
        if write["check"] in ("duplicate_value", "duplicate_pair", "duplicate_reader_value"):
            classes.append(CLASSES[2])
        if len(call["text"].strip()) > 60:
            classes.append(CLASSES[3])
        if write["check"] == "none" and (wave["wave"], write["reader"]) in capable:
            classes.append(CLASSES[4])
        if classes and call["completion_ids"]:
            yield classes, call
    for wave in row["waves"]:
        if aliases_on_board(item.answers, wave["board_before"]):
            for call in wave["answerer_samples"]:
                if call["completion_ids"]:
                    yield [CLASSES[5]], call


def teacher_update(step, notes, tokenizer):
    path = T0 / f"update_{step}/summary.json"
    if path.is_file():
        return read(path)
    rollouts = a26.SAVED / f"update_{step}/rollout.json"
    e5a = a26.OUT / "E5a" / f"update_{step}/reader_probabilities.json"
    baseline = read(e5a)["candidates"]
    rows = [row for row in read(rollouts)["rows"] if row["problem"] in notes]
    items = {item.id: item for item in a26.a25.stage_d.train_items(dict.fromkeys(row["problem"] for row in rows))}
    gold = dict(annotations(set(items), path=TRAIN_GOLD))
    metadata, pairs = [], []
    for row in rows:
        episode = row["episode"]
        item = items[row["problem"]]
        note = notes[item.id]
        candidates = list(candidate_pairs(row, item, tokenizer, note))
        for (key, alias, card, within_cap), pair in candidates:
            metadata.append((episode, item.id, (key, alias, card, within_cap), None))
            if within_cap:
                pairs.append(pair)
        capable = {key for (key, *_), _ in candidates}
        for classes, call in classified_calls(row, item, gold[item.id], capable):
            metadata.append((episode, item.id, None, classes))
            pairs.append({"prompt_ids": call["prompt_ids"], "completion_ids": call["completion_ids"], "note": note})

    adapter = a26.SAVED_ADAPTERS / f"update_{step - 1}" if step > 1 else None
    existing = adapter and (adapter / "vllm/adapter_model.safetensors").is_file()
    export = qwen_serving_adapter(adapter) if adapter else None
    try:
        scored = score_pairs(pairs, export, path.parent)
    finally:
        if export and not existing:
            rmtree(export, ignore_errors=True)

    scores = iter(scored["scores"])
    prob = {name: defaultdict(list) for name in ("teacher", "old")}
    contributions = []
    for episode, task, candidate, classes in metadata:
        if classes is not None:
            contributions.append({"episode": episode, "problem": task, "classes": classes,
                                  "rho_sum": fsum(token_log_ratios(next(scores)))})
        else:
            (wave, reader), alias, card, within_cap = candidate
            pair = next(scores) if within_cap else None
            for side in prob:
                p = exp(pair[side]["prompt_suffix_log_likelihood"]) if pair is not None else 0.
                prob[side][episode].append({"wave": wave, "reader": reader, "alias": alias, "card": card, "p": p})
    assert next(scores, None) is None
    readers = []
    for row in rows:
        episode = row["episode"]
        writes = a26.row_writes(row)
        choices = {side: a26.reader_choices(values.get(episode, ()), writes) for side, values in prob.items()}
        reference = a26.reader_choices(baseline.get(episode, ()), writes)
        assert reference.keys() == choices["teacher"].keys() == choices["old"].keys()
        for key, teacher in choices["teacher"].items():
            readers.append({"episode": episode, "problem": row["problem"], "wave": key[0], "reader": key[1],
                            "recorded_alias": teacher["recorded_alias"], "teacher": teacher["p"],
                            "old": choices["old"][key]["p"], "old_temperature_0_7": reference[key]["p"]})
    result = {"readers": readers, "contributions": contributions, "scoring": scored,
              "inputs": [source(path) for path in (NOTE_FILE, rollouts, e5a, TRAIN_GOLD)],
              "rollout_adapter": source(adapter / "adapter_model.safetensors") if adapter else None}
    write_json(path, result)
    return result


def gate_summary(updates):
    readers = [row for update in updates for row in update["readers"]]
    categories = {"All": readers, "Recorded alias": [row for row in readers if row["recorded_alias"]],
                  "Other recorded output": [row for row in readers if not row["recorded_alias"]]}
    bootstrap = Bootstrap.create({row["problem"] for row in readers}) if readers else None
    probabilities = {name: {"n": len(rows), **{field: mean(row[field] for row in rows) if rows else None
                     for field in ("teacher", "old", "old_temperature_0_7")},
                     "teacher_minus_old": mean(row["teacher"] - row["old"] for row in rows) if rows else None,
                     "ci95": compress(bootstrap, [(row["problem"], row["old"], row["teacher"]) for row in rows])[
                         "ci95"] if rows else None}
                     for name, rows in categories.items()}
    rho = defaultdict(list)
    for update in updates:
        for call in update["contributions"]:
            for category in call["classes"]:
                rho[category].append(call["rho_sum"])
    classes = {name: {"n": len(rho[name]), "mean_rho_sum": mean(rho[name]) if rho[name] else None}
               for name in CLASSES}
    difference = probabilities["All"]["teacher_minus_old"]
    return {"probabilities": probabilities, "classes": classes,
            "teacher_seconds": sum(update["scoring"]["gpu_seconds"] for update in updates),
            "gate_delta": difference, "gate_passed": difference is not None and difference >= GATE}


def teacher_check():
    path = T0 / "summary.json"
    if path.is_file():
        return
    notes = kept_notes()
    updates = []
    if notes:
        tokenizer = tokenize_qwen()
        updates = [teacher_update(step, notes, tokenizer) for step in range(1, 9)]
    write_json(path, {**gate_summary(updates), "notes": source(NOTE_FILE),
                      "inputs": [source(T0 / f"update_{step}/summary.json") for step in range(1, len(updates) + 1)]})


def timed_comparison():
    items = a25_eval.h300()
    order = list(ARMS)
    Random(a25_eval.SEED).shuffle(order)
    for arm in order:
        folder = T3 / arm
        if (folder / "a25_summary.json").is_file() and (arm == SINGLE or (folder / "board_alias.json").is_file()):
            continue
        checkpoint = ADAPTERS / arm / "update_8"
        existing = (checkpoint / "vllm/adapter_model.safetensors").is_file()
        engine = resident_engine(QWEN, async_scheduling=False, logits_processors=[PROCESSOR])
        export = None
        try:
            export = qwen_serving_adapter(checkpoint)
            select_adapter(engine, export, 8)
            entry = {"label": arm, "step": 8, "single_agent": arm == SINGLE,
                     "adapter": source(checkpoint / "adapter_model.safetensors")}
            a25_eval.summarize(engine, entry, items, folder)
            if arm == SWARM:
                rows = [read(a25_eval.row_file(folder, item)) for item in items]
                write_json(folder / "board_alias.json", {
                    "share": mean(bool(aliases_on_board(item.answers, row["waves"][-1]["board"]))
                                  for item, row in zip(items, rows, strict=True))})
        finally:
            engine.close()
            if export and not existing:
                rmtree(export, ignore_errors=True)
    write_json(T3 / "summary.json", {"order": order, "inputs": [
        source(T3 / arm / "a25_summary.json") for arm in order]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("teacher-check", "heldout"))
    args = parser.parse_args()
    if args.part == "teacher-check":
        teacher_check()
    else:
        timed_comparison()


if __name__ == "__main__":
    guarded(main)
