"""Amendment 25 E3: compare cone rescores with seeded continuations."""

import argparse
from collections import defaultdict
from dataclasses import replace
from random import Random
from shutil import rmtree
from statistics import mean

from scipy.stats import spearmanr

from . import ours_a22 as a22
from .ours_a12 import resident_engine, select_adapter
from .ours_a13 import QWEN, TOKEN_FIELDS, row_file
from .ours_a13_relay import episode
from .ours_a16 import PROCESSOR, run_branches
from .ours_a21 import cone, tokenize_qwen
from .ours_a23 import score_boards
from .ours_a25_cpu import AMENDMENT, OUT, SEED, audit_rollout, card_key
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import compact, read, source
from .ours_v4 import board_text
from .ours_v4_train import all_calls, problems
from .runtime import ROOT, guarded, write_json

DEST = OUT / "E3"
SAVED = a22.OUT / "S/evaluation_8/ungated"
CHECKPOINT = a22.ADAPTERS / "S/update_8"
QUOTAS = {"wave1": 100, "wave2": 60, "wave3+": 40}
AUDIT_FIELDS = ("duplicate_re_admitted", "multiple_wake_values", "more_prompt_changed")


def wave_group(wave):
    return f"wave{wave}" if wave <= 2 else "wave3+"


def saved_sample():
    path = DEST / "sample.json"
    items = problems()
    paths = {item.id: row_file(SAVED, item) for item in items}
    rows = {task: read(saved) for task, saved in paths.items()}
    if path.is_file():
        return read(path), items, rows
    strata = defaultdict(list)
    for item in items:
        for event in audit_rollout(item, rows[item.id]):
            strata[wave_group(event["wave"])].append(event)
    rng = Random(SEED)
    cards = [event for group, quota in QUOTAS.items()
             for event in rng.sample(strata[group], min(quota, len(strata[group])))]
    sample = {"seed": SEED, "registered": QUOTAS,
              "available": {group: len(strata[group]) for group in QUOTAS},
              "drawn": {group: sum(wave_group(card["wave"]) == group for card in cards) for group in QUOTAS},
              "cards": cards, "inputs": [source(p) for p in (AMENDMENT, *paths.values(),
                         ROOT / "data/musique/dev.jsonl", ROOT / "code/swarm/ours_a25_cpu.py")]}
    write_json(path, sample)
    return sample, items, rows


def replay(item, factual, card, *, keep, seed_offset=0):
    wave, slot = card_key(card)
    saved = factual["waves"][wave - 1]
    edited = saved if keep else {**saved, "readers": [
        {**write, "call": {**write["call"], "text": "NONE"}} if write["reader"] == slot else write
        for write in saved["readers"]]}
    calls = {call["action"]: call for call in all_calls(factual)}
    runtime = episode(item, factual["width"], label=factual["cell"], ordinal=factual["replicate"],
                      triggered_relay=True, train_answerer=True, score_outcome=False,
                      factual_prefix=factual["waves"][:wave - 1], edited_wave=edited)
    generated = []
    queries = next(runtime)
    while True:
        # A counterfactual can create a call absent from the saved rollout. It uses the usual action seed.
        requests = [replace(query, seed=saved_call["seed"] + seed_offset, cap=saved_call["cap"],
                            thinking=saved_call["thinking"], temperature=saved_call["temperature"])
                    if (saved_call := calls.get(query.action)) else replace(query, seed=query.seed + seed_offset)
                    for query in queries]
        responses = yield requests
        generated.extend(compact(call) for call in responses)
        try:
            queries = runtime.send(responses)
        except StopIteration as finished:
            row = finished.value
            assert row["episode"] == factual["episode"]
            elapsed = max(call["end"] for call in generated) - min(call["start"] for call in generated)
            return {"board": row["waves"][-1]["board"], "final_wave": row["waves"][-1]["wave"],
                    "answer": row["answer"], "calls": generated, "wall_seconds": elapsed,
                    "gpu_seconds": elapsed, **{key: sum(call[key] for call in generated) for key in TOKEN_FIELDS}}


def continuations(sample, items, rows, export):
    path = DEST / "continuations.json"
    if path.is_file():
        return read(path)
    engine = resident_engine(QWEN, async_scheduling=False, logits_processors=[PROCESSOR])
    try:
        if engine.stack != read(SAVED / "summary.json")["inference_stack"]:
            raise ValueError("E3 generation stack differs from the recorded S u8 evaluation")
        select_adapter(engine, export, 8)
        measurements = []
        for card in sample["cards"]:
            item, row = items[card["problem"]], rows[card["problem"]]
            kept = run_branches(engine, {"keep": replay(item, row, card, keep=True)})["keep"]
            match = kept["board"] == row["waves"][-1]["board"]
            rerun = None
            if match:
                rerun = run_branches(engine, {"remove": replay(item, row, card, keep=False)})["remove"]
            measurements.append({**card, "reproduced": match, "keep": kept, "rerun": rerun})
        result = {"cards": measurements, "load_seconds": engine.load_seconds, "inference_stack": engine.stack}
        write_json(path, result)
        return result
    finally:
        engine.close()


def score_cards(measurements, items, rows, export):
    pending, all_queries = [], {}
    for card in measurements:
        if not card["reproduced"]:
            continue
        item, row = items[card["problem"]], rows[card["problem"]]
        board = row["waves"][-1]["board"]
        writes = {(wave["wave"], write["reader"]): write for wave in row["waves"] for write in wave["readers"]}
        root = next(index for index, entry in enumerate(board) if card_key(entry) == card_key(card))
        removed, _ = cone(board, writes, root)
        remaining = [entry for index, entry in enumerate(board) if index not in removed]
        variants = {"factual": board, "rescore": remaining, "rerun": card["rerun"]["board"]}
        keys = {}
        for name, cards in variants.items():
            # The final prompt and its exact-value licence depend on the displayed board.
            key = item.id, board_text(cards, prime=True)
            all_queries.setdefault(key, (item, row, {name: (cards, ())}))
            keys[name] = key
        pending.append((card, keys))
    if not pending:
        return None
    scores, scoring = score_boards(tokenize_qwen(), all_queries.values(), CHECKPOINT, export, DEST)
    scored = {key: {"s_sync": value, "score_path": path}
              for key, value, path in zip(all_queries, scores, scoring["score_paths"], strict=True)}
    for card, keys in pending:
        card["board_scores"] = {name: scored[key] for name, key in keys.items()}
        factual, rescore, rerun = (cell["s_sync"] for cell in card["board_scores"].values())
        card.update(rescore_credit=factual - rescore, rerun_credit=factual - rerun)
    return scoring


def measures(cards, *, report_credit=True):
    scored = [card for card in cards if card["reproduced"]]
    out = {"drawn": len(cards), "reproduced": len(scored),
           "reproduction_rate": len(scored) / len(cards) if cards else None,
           "nonzero_rerun": None, "sign_agreement": None, "spearman": None, "mean_absolute_difference": None}
    if scored and report_credit:
        a = [card["rescore_credit"] for card in scored]
        b = [card["rerun_credit"] for card in scored]
        sign = [first * second > 0 for first, second in zip(a, b, strict=True) if second != 0]
        out.update(nonzero_rerun=len(sign), sign_agreement=mean(sign) if sign else None,
                   spearman=float(spearmanr(a, b).statistic) if len(set(a)) > 1 and len(set(b)) > 1 else None,
                   mean_absolute_difference=mean(abs(first - second) for first, second in zip(a, b, strict=True)))
    return out


def r1(metrics):
    sign, correlation = metrics["sign_agreement"], metrics["spearman"]
    if sign is None or correlation is None:
        return None
    return sign >= .80 and correlation >= .60


def run():
    path = DEST / "summary.json"
    if path.is_file():
        return
    sample, items, rows = saved_sample()
    by_id = {item.id: item for item in items}
    ephemeral = not (CHECKPOINT / "vllm/adapter_model.safetensors").is_file()
    export = qwen_serving_adapter(CHECKPOINT)
    try:
        replayed = continuations(sample, by_id, rows, export)
        cards = replayed["cards"]
        scoring = score_cards(cards, by_id, rows, export)
        metrics = {"pooled": measures(cards)}
        for group in QUOTAS:
            metrics[group] = measures([card for card in cards if wave_group(card["wave"]) == group],
                                      report_credit=group != "wave3+")
        for field in AUDIT_FIELDS:
            metrics[field] = measures([card for card in cards if card[field]])
        pooled = metrics["pooled"]
        r1_by_wave = {group: r1(metrics[group]) for group in QUOTAS}
        write_json(path, {"sample": source(DEST / "sample.json"), "available": sample["available"],
                          "registered": sample["registered"], "drawn": sample["drawn"], "cards": cards,
                          "metrics": metrics, "predictions": {"R1": r1(pooled)}, "r1_by_wave": r1_by_wave,
                          "scoring": scoring,
                          "replay_stack": replayed["inference_stack"], "replay_load_seconds": replayed["load_seconds"],
                          "inputs": [source(p) for p in (DEST / "continuations.json", ROOT / "code/swarm/ours_a25_replay.py",
                                     ROOT / "code/swarm/ours_a13_relay.py", ROOT / "code/swarm/ours_a21.py",
                                     ROOT / "code/swarm/ours_a23.py", ROOT / "code/swarm/alias_scoring.py",
                                     SAVED / "summary.json", CHECKPOINT / "adapter_config.json",
                                     CHECKPOINT / "adapter_model.safetensors")]})
        print(f"E3 reproduced {pooled['reproduced']}/{pooled['drawn']} final boards", flush=True)
    finally:
        if ephemeral:
            rmtree(export, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sample", "run"))
    if parser.parse_args().action == "run":
        run()
    else:
        print(saved_sample()[0]["drawn"])


if __name__ == "__main__":
    guarded(main)
