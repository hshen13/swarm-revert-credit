"""Amendment 23 measurements on the saved A21 batch and stage-D boards."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from random import Random
from shutil import rmtree
from time import monotonic

from . import alias_scoring, ours_a21 as law, ours_a21_response as response
from .ours_a12 import load_trainer, resident_engine, select_adapter
from .ours_a13 import row_file
from .ours_a16 import PROCESSOR
from .ours_a20 import score_aliases
from .ours_a22 import ADAPTERS as A22_ADAPTERS, OUT as A22_OUT
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import check_answer, compact, read, source
from .ours_v4_stage_a import ANNOTATION, annotations, hop_fact
from .runtime import ROOT, SEED, guarded, write_json
from .scoring import score_problem
from .smoke_budget import gpu_holds
from .tasks import stable_seed

OUT = ROOT / "results/a23"
AMENDMENT = ROOT / "amend/AMENDMENT_23_coupling_and_distraction.md"
TRAIN_GOLD = ROOT / "data/raw/musique_train.jsonl"
TRAIN_DATA = ROOT / "data/musique/train.jsonl"
DEV_DATA = ROOT / "data/musique/dev.jsonl"
READOUTS = (
    ("D0", "D0′ (a′)", law.READOUTS[0], None, 11),
    ("S4", "S u4", A22_OUT / "S/evaluation_4/ungated", A22_ADAPTERS / "S/update_4", 25),
    ("S8", "S u8", A22_OUT / "S/evaluation_8/ungated", A22_ADAPTERS / "S/update_8", 31),
    ("M8", "BL-MAGRPO-8 u8", A22_OUT / "BL-MAGRPO-8/evaluation_8/ungated",
     A22_ADAPTERS / "BL-MAGRPO-8/update_8", 16),
)
VARIANTS = ("full", "gold_only", "half_removed")
SAMPLE_SEEDS = tuple(range(8))
CAP = 1800


def holder_mask(observations, items, gold):
    support = {problem: {hop["paragraph"] for hop in hops} for problem, hops in gold.items()}
    shares = {}
    flags = []
    for row, _, write in observations:
        key = row["problem"], row["share_count"]
        if key not in shares:
            hands = items[key[0]].policy_input().policy_evidence_indices(key[1])
            shares[key] = [bool(support[key[0]].intersection(hand)) for hand in hands]
        flags.append(shares[key][write["share"]])
    return flags


def partition_credit(credit, holders):
    k1, k2 = [], []
    for amount, holder in zip(credit, holders, strict=True):
        k1.append(amount if holder else 0.)
        k2.append(0. if holder else amount)
    return {"K1": k1, "K2": k2}


def credit_inputs():
    rows, items = response.batch()
    observations = law.reader_observations(rows)
    gold = dict(annotations(set(items), path=TRAIN_GOLD))
    e5 = read(response.OUT / "shares.json")["weights"]["E5"]
    holders = holder_mask(observations, items, gold)
    return rows, observations, e5, holders


def coupling(cell):
    path = OUT / f"{cell}.json"
    if path.is_file():
        return
    import torch

    rows, observations, e5, holders = credit_inputs()
    mask = partition_credit(e5, holders)[cell]
    base_path, shares_path, probes_path = (response.OUT / f"{name}.json" for name in ("base", "shares", "probes"))
    base, probes = read(base_path), read(probes_path)["probes"]
    calls = [write["call"] for _, _, write in observations if write["call"]["completion_ids"]]
    old = {id(call): score for call, score in zip(calls, base["old"], strict=True)}
    weights = defaultdict(list)
    for (row, _, write), advantage in zip(observations, mask, strict=True):
        weights[row["problem"]].append((write["call"], advantage))
    policy, optimizer, parameters, pad = load_trainer(law.QWEN)
    steps = response.optimize(policy, optimizer, parameters, pad, rows, weights, old, 8)
    after, cost = response.probe_scores(policy, pad, probes)
    contrasts, changes = response.contrasts(probes, base["scores"], after)
    write_json(path, {"cell": cell, "contrasts": contrasts, "probe_changes": changes,
                      "optimizer_steps": steps, "probe_cost": cost,
                      "credited_outputs": sum(bool(value) for value in mask),
                      "all_e5_nonzero": sum(bool(value) for value in e5),
                      "inference_stack": {"framework": "transformers", "torch": torch.__version__,
                                          "dtype": str(policy.dtype), "padding": "right",
                                          "model_revision": law.snapshot(law.QWEN).name},
                      "inputs": [source(p) for p in (AMENDMENT, law.ROLLOUT, TRAIN_GOLD, TRAIN_DATA,
                                                     base_path, shares_path, probes_path)]})
    print(f"Amendment 23 {cell}: saved P1–P4 after {len(steps)} optimizer steps.", flush=True)


def rebuilds(problem, board, hops):
    non_gold = [i for i, card in enumerate(board) if not any(hop_fact(card, hop) for hop in hops)]
    random_half = sorted(Random(stable_seed(SEED, "A23", "distraction", problem))
                         .sample(non_gold, len(non_gold) // 2))
    result = {}
    for label, removed in zip(VARIANTS, ([], non_gold, random_half), strict=True):
        excluded = set(removed)
        result[label] = ([card for i, card in enumerate(board) if i not in excluded], removed)
    return result


def development_boards():
    items = law.stage_d.problems()
    gold = dict(annotations({item.id for item in items}))
    for key, label, folder, checkpoint, expected in READOUTS:
        eligible, inputs = [], []
        for item in items:
            path = row_file(folder, item)
            row = read(path)
            inputs.append(source(path))
            board = row["waves"][-1]["board"]
            hops = gold[item.id]
            if any(hop_fact(card, hops[-1]) for card in board):
                eligible.append((item, row, rebuilds(item.id, board, hops)))
        assert len(eligible) == expected, (label, expected, len(eligible))
        yield key, label, checkpoint, eligible, inputs


def sample_boards(engine, eligible, adapter):
    requests = []
    for item, row, variants in eligible:
        for cards, _ in variants.values():
            request = response.final_board_request(item, row, cards)
            saved = row["waves"][-1]["answerer"]
            assert request.cap == saved["cap"] and request.thinking == saved["thinking"]
            requests.extend(replace(request, seed=seed, adapter=adapter,
                                    temperature=saved["temperature"]) for seed in SAMPLE_SEEDS)
    started = monotonic()
    calls = iter(engine.generate(requests))
    elapsed = monotonic() - started
    boards = []
    for item, row, variants in eligible:
        measurements = {}
        for variant, (_, removed) in variants.items():
            samples = []
            for _ in SAMPLE_SEEDS:
                call = next(calls)
                answer = check_answer(call["text"])
                samples.append({**compact(call), "answer": answer, "em": score_problem(answer, item)[0]})
            measurements[variant] = {"removed": removed, "calls": samples,
                                     "distinct_outputs": len({call["text"] for call in samples})}
        boards.append({"problem": item.id, "saved_answerer_final": row["waves"][-1]["final_answerer"],
                       "variants": measurements})
    return {"rows": boards, "sampling_seconds": elapsed, "inference_stack": engine.stack,
            "load_seconds": engine.load_seconds}


def score_boards(tokenizer, eligible, checkpoint, export, folder, *, resume_batches=False):
    queries, selections = [], []
    for item, row, variants in eligible:
        for cards, _ in variants.values():
            request = response.final_board_request(item, row, cards)
            actions, selection = response.sync_query(tokenizer, item, request, cards, len(queries))
            queries.append(actions)
            selections.append(selection)

    trainer = None

    def fallback(groups):
        nonlocal trainer
        if trainer is None:
            trainer = load_trainer(law.QWEN, checkpoint, resume_optimizer=False)
        policy, _, _, pad = trainer
        return score_aliases(policy, pad, "right", groups)

    scoring = alias_scoring.score(law.QWEN, export, queries, folder, fallback, resume_batches=resume_batches)
    return [response.probabilities(scoring["log_scores"], query)[1] for query in selections], scoring


def distraction():
    dest = OUT / "D"
    tokenizer = law.tokenize_qwen()
    for key, label, checkpoint, eligible, inputs in development_boards():
        folder = dest / key
        path = folder / "summary.json"
        if path.is_file():
            continue
        export = None
        ephemeral = False
        if checkpoint:
            ephemeral = not (checkpoint / "vllm/adapter_model.safetensors").is_file()
            export = qwen_serving_adapter(checkpoint)
            inputs.extend(source(checkpoint / name) for name in ("adapter_config.json", "adapter_model.safetensors"))
        try:
            sample_path = folder / "samples.json"
            if not sample_path.is_file():
                options = {"async_scheduling": False, "logits_processors": [PROCESSOR]} if checkpoint else {}
                engine = resident_engine(law.QWEN, **options)
                try:
                    if export:
                        select_adapter(engine, export, int(checkpoint.name.split("_")[-1]))
                    sampled = sample_boards(engine, eligible, bool(export))
                    write_json(sample_path, sampled)
                finally:
                    engine.close()
            sampled = read(sample_path)
            values, scoring = score_boards(tokenizer, eligible, checkpoint, export, folder)
            for entry, value, scorer in zip(
                    (row["variants"][variant] for row in sampled["rows"] for variant in VARIANTS),
                    values, scoring["score_paths"], strict=True):
                entry.update(s_sync=value, score_path=scorer)
            write_json(path, {"readout": label, **sampled, "scoring": scoring,
                              "inputs": [source(p) for p in (AMENDMENT, ANNOTATION, DEV_DATA, sample_path)] + inputs})
            print(f"Amendment 23 D {label}: saved {len(eligible)} boards.", flush=True)
        finally:
            if ephemeral:
                rmtree(export, ignore_errors=True)


def remaining(cell):
    # A65 gives each cell its own ceiling. The registration also caps K in aggregate.
    pattern = "a23_D_link*.log" if cell == "D" else "a23_K*_link*.log"
    used = sum(int((end - start).total_seconds()) + 1 for _, start, end in gpu_holds(ROOT / "logs", pattern))
    return max(0, CAP - used - 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "remaining"))
    parser.add_argument("cell", choices=("K1", "K2", "D"))
    args = parser.parse_args()
    if args.action == "remaining":
        print(remaining(args.cell))
    elif args.cell == "D":
        distraction()
    else:
        coupling(args.cell)


if __name__ == "__main__":
    guarded(main)
