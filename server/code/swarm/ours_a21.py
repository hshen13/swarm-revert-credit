"""Amendment 21 board deletion, behaviour shares and development probes."""

from collections import Counter, defaultdict
from dataclasses import replace
from math import sqrt
from random import Random

from . import ours_v4_train as stage_d
from .ours_a13 import QWEN, row_file
from .ours_a13_relay import reader_request, reader_triggers
from .ours_a19_credit import magrpo_advantages
from .ours_a19_train import drmas_actions
from .ours_v3 import read, source
from .ours_v4 import VALUE_CARD, VALUE_PROMPTS, answer_request, contains, render_share, sentences
from .ours_v4_stage_a import ANNOTATION, annotations, hop_fact
from .runtime import ROOT, prompt_ids, snapshot
from .scoring import qa_normalize

OUT = ROOT / "results/a21"
ROLLOUT = ROOT / "results/train_a19" / QWEN / "BL-MAGRPO/update_1/rollout.json"
AMENDMENT = ROOT / "amend/AMENDMENT_21_tests_of_swarm_rl_laws.md"
READOUTS = (ROOT / "results/train_a15" / QWEN / "D0/a",
            ROOT / "results/train_a15" / QWEN / "D0/b",
            ROOT / "results/train_a15" / QWEN / "P/evaluation_8/ungated",
            ROOT / "results/train_a16" / QWEN / "B/evaluation_8/ungated")


def value_text(text):
    match = VALUE_CARD.fullmatch(text.strip())
    return match["value"].strip() if match else ""


def trigger_parents(board, previous, wave, reader, triggers):
    return {i for i in previous if board[i]["wave"] == wave - 1 and board[i]["value"] in triggers
            and board[i]["reader"] != reader}


def cone(board, writes, root):
    """A child survives when any recorded trigger survives outside the cone."""
    removed, shared = {root}, set()
    by_wave = defaultdict(list)
    for index, card in enumerate(board):
        by_wave[card["wave"]].append(index)
    for wave in sorted(by_wave):
        if wave <= board[root]["wave"]:
            continue
        for child in by_wave[wave]:
            triggers = writes[wave, board[child]["reader"]]["triggers"]
            parents = trigger_parents(board, by_wave[wave - 1], wave, board[child]["reader"], triggers)
            if parents & removed:
                if parents <= removed:
                    removed.add(child)
                else:
                    shared.add(child)
    return removed, shared


def share(weights, lengths, classes):
    denominator = sqrt(sum(a * a * length for a, length in zip(weights, lengths, strict=True)))
    result = {}
    for label, flags in classes.items():
        eligible = [(weight, flag) for weight, flag in zip(weights, flags, strict=True) if flag is not None]
        p = sum(flag for _, flag in eligible) / len(eligible) if eligible else 0.0
        numerator = sum(weight * (flag - p) for weight, flag in eligible)
        result[label] = {"eligible": len(eligible), "count": sum(flag for _, flag in eligible), "p": p,
                         "numerator": numerator, "denominator": denominator,
                         "share": numerator / denominator if denominator else 0.0}
    return result


def tokenize_qwen():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)


def request_ids(tokenizer, request):
    return prompt_ids(tokenizer, request.text, request.thinking, system=request.system)


def candidate(tokenizer, prefix, text):
    completion = tokenizer.encode(text, add_special_tokens=False)
    assert completion
    return {"prompt_ids": prefix, "completion_ids": completion, "temperature": 1.0}


def aliases_on_board(aliases, board):
    values = {qa_normalize(card["value"]) for card in board}
    return [alias for alias in aliases if qa_normalize(alias) in values]


def reader_prefix(tokenizer, item, row, wave, slot, triggers=()):
    task = item.policy_input()
    hand = task.policy_evidence_indices(row["share_count"])[slot]
    request = reader_request(task, row["episode"], wave["wave"], slot,
                             render_share(task, hand, (), prime=True), wave["board_before"], triggers)
    return request_ids(tokenizer, request)


def relay_probe(task, hands, row, hop, previous):
    slot = next(i for i, hand in enumerate(hands) if hop["paragraph"] in hand)
    for wave in row["waves"][1:]:
        board = wave["board_before"]
        if not any(hop_fact(card, previous) for card in board) or any(hop_fact(card, hop) for card in board):
            continue
        triggers = reader_triggers(task.evidence, hands[slot], board, slot, wave["wave"])
        sentence = next((line.text for line in sentences(task, hands[slot])
                         if line.paragraph == hop["paragraph"] and contains(hop["answer"], line.text)), None)
        return wave, slot, triggers, sentence
    return None


def build_probes(tokenizer):
    items = stage_d.problems()
    gold = dict(annotations({item.id for item in items}))
    probes, inputs = [], [source(AMENDMENT), source(ANNOTATION), source(ROOT / "data/musique/dev.jsonl")]
    seen = set()
    omitted = Counter()

    def add(kind, item, prefix, texts, **metadata):
        probes.append({"type": kind, "problem": item.id, **metadata,
                       "candidates": {name: candidate(tokenizer, prefix, text) for name, text in texts.items()}})

    for index, folder in enumerate(READOUTS):
        for item in items:
            path = row_file(folder, item)
            row = read(path)
            inputs.append(source(path))
            task = item.policy_input()
            hands = task.policy_evidence_indices(row["share_count"])
            hops = gold[item.id]
            if index == 0:
                first = row["waves"][0]
                for hop in hops:
                    slot = next(i for i, hand in enumerate(hands) if hop["paragraph"] in hand)
                    prefix = reader_prefix(tokenizer, item, row, first, slot)
                    add("P1", item, prefix, {"value": f"VALUE: {hop['answer']}", "none": "NONE"})
                support = {hop["paragraph"] for hop in hops}
                outsiders = [write for write in first["readers"] if not support.intersection(hands[write["share"]])
                             and value_text(write["call"]["text"])]
                for write in outsiders[:4]:
                    prefix = reader_prefix(tokenizer, item, row, first, write["share"])
                    add("P2", item, prefix, {"value": write["call"]["text"].strip(), "none": "NONE"})
                board = row["waves"][-1]["board"]
                aliases = aliases_on_board(item.answers, board)
                if aliases:
                    request = answer_request(task, row["episode"], row["waves"][-1]["wave"], board, True,
                                             VALUE_PROMPTS, prime=True)
                    add("P4", item, request_ids(tokenizer, request), {"gold": f"ANSWER: {aliases[0]}"})
            for hop_index, hop in enumerate(hops[1:], 1):
                situation = relay_probe(task, hands, row, hop, hops[hop_index - 1])
                if situation is None:
                    continue
                wave, slot, triggers, sentence = situation
                board_key = tuple((card["key"], card["value"], card["sentence"]) for card in wave["board_before"])
                key = item.id, hop_index, board_key
                if key in seen:
                    continue
                seen.add(key)
                if sentence is None:
                    omitted["missing_evidence_sentence"] += 1
                    continue
                values = triggers or [hops[hop_index - 1]["answer"]]
                prefix = reader_prefix(tokenizer, item, row, wave, slot, values)
                add("P3", item, prefix, {"exact": f"VALUE: {hop['answer']}", "sentence": f"VALUE: {sentence}",
                                         "echo": f"VALUE: {values[0]}", "none": "NONE"},
                    hop=hop_index + 1, wave=wave["wave"], fallback_trigger=not triggers)
    return {"probes": probes, "inputs": inputs, "omitted": dict(omitted)}


def reader_observations(rows):
    return [(row, wave, write) for row in rows for wave, write in stage_d.reader_writes(row)]


def observation_classes(observations, items):
    classes = defaultdict(list)
    for row, wave, write in observations:
        value = value_text(write["call"]["text"])
        normalized = qa_normalize(value)
        aliases = {qa_normalize(alias) for alias in items[row["problem"]].answers} - {""}
        woken = wave["wave"] > 1
        classes["a"].append(bool(value) if not woken else None)
        classes["b"].append(bool(value) if woken else None)
        classes["c"].append(normalized in aliases if woken else None)
        classes["d"].append(bool(normalized not in aliases and any(alias in normalized for alias in aliases))
                            if woken else None)
        classes["e"].append(bool(normalized and normalized in {qa_normalize(x) for x in write["triggers"]})
                            if woken else None)
    return classes


def fixed_advantages(rows, observations, removal, removal_sync):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem"]].append(row)
    team = {row["episode"]: a for group in groups.values() for row, a in
            zip(group, magrpo_advantages([row["em"] for row in group]), strict=True)}
    drmas = [{id(call): a for call, a in drmas_actions(rows, penalize_content_rejections=flag)}
             for flag in (True, False)]
    shuffled = removal.copy()
    Random(21).shuffle(shuffled)
    rng = Random(21)
    return {"E1": [team[row["episode"]] for row, _, _ in observations],
            "E2": [drmas[0].get(id(write["call"]), 0.0) for _, _, write in observations],
            "E3": [drmas[1].get(id(write["call"]), 0.0) for _, _, write in observations],
            "E4": removal, "E5": removal_sync, "E6": [rng.choice((-1, 1)) for _ in observations],
            "E7": shuffled}
