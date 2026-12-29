"""Replay sampled card deletions and compare their LoRA policy gradients."""

import argparse
from math import isfinite
from pathlib import Path
from shutil import rmtree
from statistics import mean, stdev
from time import monotonic

from scipy.stats import spearmanr

from . import ours_a25_replay as e3, ours_a34 as a34
from .ours_a12 import load_trainer, replay, resident_engine, select_adapter, training_replay_batches
from .ours_a13 import QWEN, row_file
from .ours_a13_relay import reader_request
from .ours_a16 import PROCESSOR, run_branches
from .ours_a21 import cone, request_ids, tokenize_qwen
from .ours_a23 import score_boards
from .ours_a25_cpu import card_key
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import read, source
from .ours_v4 import board_text, render_share, sentences
from .runtime import guarded, write_json

OUT = a34.OUT / "audit"
REPEATS = range(4)
BATCH_CARDS = 4


def saved():
    sample = a34.freeze_sample()
    items = {item.id: item for item in a34.h300()}
    folder = a34.saved_full("S", "H300")
    rows = {task: read(row_file(folder, items[task])) for task in {card["problem"] for card in sample["cards"]}}
    return sample, items, rows, folder / "a25_summary.json"


def pending_batches(cards):
    return [(OUT / "reruns" / f"{index:03}.json", cards[offset:offset + BATCH_CARDS])
            for index, offset in enumerate(range(0, len(cards), BATCH_CARDS))]


def rerun(cards, items, rows, stack_path, export):
    batches = pending_batches(cards)
    todo = [(path, batch) for path, batch in batches if not path.is_file()]
    if not todo:
        return
    engine = resident_engine(QWEN, async_scheduling=False, logits_processors=[PROCESSOR])
    try:
        if engine.stack != read(stack_path)["inference_stack"]:
            raise ValueError("The audit's serving settings differ from S u8 H300")
        select_adapter(engine, export, 8)
        for path, batch in todo:
            started = monotonic()
            branches = {(index, offset): e3.replay(items[card["problem"]], rows[card["problem"]], card, keep=False,
                                                  seed_offset=offset)
                        for index, card in enumerate(batch) for offset in REPEATS}
            results = run_branches(engine, branches)
            payload = [{**card, "reruns": [results[index, offset] for offset in REPEATS]}
                       for index, card in enumerate(batch)]
            write_json(path, {"cards": payload, "load_seconds": engine.load_seconds,
                              "gpu_seconds": monotonic() - started, "inference_stack": engine.stack})
    finally:
        engine.close()


def audit_scores(tokenizer, batch_paths, items, rows, export):
    path = OUT / "scores.json"
    if path.is_file():
        return read(path)
    pending, queries = [], {}
    for batch in batch_paths:
        for card in read(batch)["cards"]:
            task = card["problem"]
            row = rows[task]
            board = row["waves"][-1]["board"]
            writes = {(wave["wave"], write["reader"]): write for wave, write in a34.stage_d.reader_writes(row)}
            root = next(index for index, entry in enumerate(board) if card_key(entry) == card_key(card))
            removed, _ = cone(board, writes, root)
            remaining = [entry for index, entry in enumerate(board) if index not in removed]
            keys = []
            for cards in [board, remaining, *(branch["board"] for branch in card["reruns"])]:
                key = task, board_text(cards, prime=True)
                queries.setdefault(key, (items[task], row, {"score": (cards, ())}))
                keys.append(key)
            pending.append(({key: value for key, value in card.items() if key != "reruns"}, keys))
    values, details = score_boards(tokenizer, queries.values(), e3.CHECKPOINT, export, OUT, resume_batches=True)
    scores = dict(zip(queries, values, strict=True))
    cards = []
    for card, keys in pending:
        factual, removed, *reruns = (scores[key] for key in keys)
        cards.append({**card, "factual_score": factual, "rescore_deleted_score": removed, "rerun_scores": reruns,
                      "rescore_credit": factual - removed, "rerun_credit": factual - mean(reruns),
                      "rerun_sd": stdev(reruns)})
    result = {"cards": cards, "scoring": details, "inputs": [source(batch) for batch in batch_paths]}
    write_json(path, result)
    return result


def recorded_action(tokenizer, item, row, card, stops):
    wave = row["waves"][card["wave"] - 1]
    write = next(write for write in wave["readers"] if write["reader"] == card["reader"])
    call = write["call"]
    task = item.policy_input()
    hand = task.policy_evidence_indices(row["share_count"])[write["share"]]
    share = render_share(task, hand, sentences(task, hand), prime=True)
    request = reader_request(task, row["episode"], wave["wave"], write["reader"], share,
                             wave["board_before"], write["triggers"])
    prefix = request_ids(tokenizer, request)
    tokens = tokenizer.encode(call["text"], add_special_tokens=False)
    assert len(prefix) == call["prompt_tokens"] and tokenizer.decode(tokens) == call["text"]
    action = {"prompt_ids": prefix, "completion_ids": tokens, "temperature": call["temperature"]}
    if call["finish"] == "stop":
        action["completion_ids"] = [*tokens, stops[0]]
        action["terminal_token_ids"] = stops
    assert len(action["completion_ids"]) == call["completion_tokens"]
    return action


def gradients(scored, tokenizer, items, rows, stops):
    import torch

    started = monotonic()
    uniform = [card for card in scored["cards"] if "uniform" in card["samples"]]
    assert len(uniform) == 300
    actions = [(recorded_action(tokenizer, items[card["problem"]], rows[card["problem"]], card, stops),
                (card["rescore_credit"], card["rerun_credit"])) for card in uniform]
    policy, _, parameters, pad = load_trainer(QWEN, e3.CHECKPOINT, resume_optimizer=False)
    policy.eval()
    vectors = []
    for column in range(2):
        sums = [torch.zeros_like(parameter, device="cpu", dtype=torch.float32) for parameter in parameters]
        for batch in training_replay_batches(QWEN, actions):
            if not any(weights[column] for _, weights in batch):
                continue
            values, mask = replay(policy, batch, pad, "right")
            weights = values.new_tensor([pair[column] for _, pair in batch])
            loss = (values.masked_fill(~mask, 0).sum(dim=1) * weights).sum()
            for total, gradient in zip(sums, torch.autograd.grad(loss, parameters), strict=True):
                total.add_(gradient.detach().to(device="cpu", dtype=torch.float32))
        vectors.append(sums)
    def dot(a, b):
        return sum(float(torch.dot(x.flatten().double(), y.flatten().double())) for x, y in zip(a, b, strict=True))

    rescore, rerun = vectors
    nr, nb = dot(rescore, rescore)**.5, dot(rerun, rerun)**.5
    assert all(isfinite(norm) for norm in (nr, nb))
    elapsed = monotonic() - started
    return {"cards": len(actions), "cosine": dot(rescore, rerun) / (nr * nb) if nr and nb else None,
            "norm_ratio": nr / nb if nb else None, "rescore_norm": nr, "rerun_norm": nb,
            "terminal_tokens_marginalized": sum("terminal_token_ids" in action for action, _ in actions),
            "prompt_tokens_per_pass": sum(len(action["prompt_ids"]) for action, _ in actions),
            "completion_tokens_per_pass": sum(len(action["completion_ids"]) for action, _ in actions),
            "wall_seconds": elapsed, "gpu_seconds": elapsed, "cached_prompt_tokens": 0}


def metrics(cards):
    a, b = [card["rescore_credit"] for card in cards], [card["rerun_credit"] for card in cards]
    pairs = list(zip(a, b, strict=True))
    sign = [x * y > 0 for x, y in pairs if y != 0]
    return {"cards": len(cards), "nonzero_rerun": len(sign), "sign_agreement": mean(sign) if sign else None,
            "spearman": float(spearmanr(a, b).statistic) if len(set(a)) > 1 and len(set(b)) > 1 else None,
            "mean_signed_difference": mean(x - y for x, y in pairs) if pairs else None,
            "mean_absolute_difference": mean(abs(x - y) for x, y in pairs) if pairs else None,
            "mean_rerun_sd": mean(card["rerun_sd"] for card in cards) if cards else None}


def run(phase):
    sample, items, rows, stack_path = saved()
    cards = sample["cards"]
    if phase in ("rerun", "score"):
        ephemeral = not (e3.CHECKPOINT / "vllm/adapter_model.safetensors").is_file()
        export = qwen_serving_adapter(e3.CHECKPOINT)
        try:
            if phase == "rerun":
                rerun(cards, items, rows, stack_path, export)
            else:
                audit_scores(tokenize_qwen(), [path for path, _ in pending_batches(cards)], items, rows, export)
        finally:
            if ephemeral:
                rmtree(export, ignore_errors=True)
    elif not (OUT / "summary.json").is_file():
        scores = read(OUT / "scores.json")
        gradient = gradients(scores, tokenize_qwen(), items, rows, read(stack_path)["inference_stack"]["stop_token_ids"])
        groups = ("uniform", *e3.AUDIT_FIELDS)
        write_json(OUT / "summary.json", {"gradient": gradient,
                   "metrics": {key: metrics([card for card in scores["cards"] if key in card["samples"]]) for key in groups},
                   "inputs": [source(path) for path in (a34.SAMPLE, OUT / "scores.json", stack_path,
                              e3.CHECKPOINT / "adapter_model.safetensors", Path(__file__))]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("rerun", "score", "gradient", "progress"))
    phase = parser.parse_args().phase
    if phase == "progress":
        print(sum(path.is_file() for path, _ in pending_batches(a34.freeze_sample()["cards"])))
    else:
        run(phase)


if __name__ == "__main__":
    guarded(main)
