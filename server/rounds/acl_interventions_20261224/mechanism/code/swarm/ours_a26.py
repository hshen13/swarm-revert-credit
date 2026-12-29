"""Amendment 26 expected-consequence credit on the recorded relay graph."""

import argparse
from collections import defaultdict
from functools import partial
from itertools import combinations
from math import exp, fsum, prod
from shutil import rmtree
from time import monotonic

from . import ours_a22 as a22, ours_a25_train as a25
from .ours_a12 import load_trainer
from .ours_a19_train import UPDATES
from .ours_a21 import aliases_on_board, cone, tokenize_qwen, trigger_parents
from .ours_a21_response import final_board_request, probabilities, score_sequences, sync_query
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import read, source
from .ours_v4 import board_text, check_card, sentences
from .runtime import ROOT, guarded, write_json
from .scoring import qa_normalize

OUT = ROOT / "results/a26"
SAVED = a25.OUT / "S-s2"
SAVED_ADAPTERS = a25.ADAPTERS / "S-s2"
AMENDMENT = ROOT / "amend/AMENDMENT_26_expected_consequence_credit.md"
READER_LIMIT = 3


def card_key(card):
    return card["wave"], card["reader"]


def row_writes(row):
    return {(wave["wave"], write["reader"]): write
            for wave, write in a25.stage_d.reader_writes(row)}


def reader_candidates(row, item, tokenizer):
    task = item.policy_input()
    hands = task.policy_evidence_indices(row["share_count"])
    aliases = tuple(dict.fromkeys(alias for alias in item.answers if qa_normalize(alias)))
    end_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
    unknown = tokenizer.unk_token_id
    assert end_turn is not None and end_turn != unknown
    for wave, write in a25.stage_d.reader_writes(row):
        if wave["wave"] < 2:
            continue
        assert write["triggers"]
        share, reader = write["share"], write["reader"]
        evidence = sentences(task, hands[share])
        call = write["call"]
        assert call["temperature"] == 0.7
        for alias in aliases:
            text = f"VALUE: {alias}"
            status, card, *_ = check_card(text, reader, evidence, task.question, wave["board_before"], (),
                                          value_only=True, reject_duplicate_value=True)
            if status != "posted":
                continue
            completion = tokenizer.encode(text, add_special_tokens=False) + [end_turn]
            yield (wave["wave"], reader), alias, {**card, "share": share, "wave": wave["wave"]}, {
                "prompt_ids": call["prompt_ids"], "completion_ids": completion,
                "temperature": call["temperature"], "within_cap": len(completion) <= call["cap"],
            }


def score_readers(tokenizer, trainer, rows, items, folder):
    path = folder / "reader_probabilities.json"
    if path.is_file():
        return read(path)
    candidates = [(row["episode"], key, alias, card, call)
                  for row in rows for key, alias, card, call in reader_candidates(
                      row, items[row["problem"]], tokenizer)]
    calls = [candidate[-1] for candidate in candidates if candidate[-1]["within_cap"]]
    policy, _, _, pad = trainer
    scores, cost = score_sequences(policy, pad, calls)
    logps = iter(scores)
    outputs = defaultdict(list)
    for episode, (wave, reader), alias, card, call in candidates:
        logp = next(logps) if call["within_cap"] else None
        outputs[episode].append({"wave": wave, "reader": reader, "alias": alias, "card": card,
                                 "p": exp(logp) if logp is not None else 0., "logp": logp,
                                 "prompt_tokens": len(call["prompt_ids"]), "cached_prompt_tokens": 0,
                                 "completion_tokens": len(call["completion_ids"])})
    result = {"candidates": outputs, "cost": cost, "temperature": 0.7, "top_p": 1.0, "top_k": 0,
              "scorer": "temperature-scaled training-model forward without gradients"}
    write_json(path, result)
    return result


def reader_choices(candidates, writes):
    groups = defaultdict(list)
    for record in candidates:
        groups[record["wave"], record["reader"]].append(record)
    choices = {}
    for key, aliases in groups.items():
        best = max(aliases, key=lambda alias: alias["p"])
        write = writes[key]
        names = {qa_normalize(alias["alias"]) for alias in aliases}
        recorded_alias = bool(write["posted"] and qa_normalize(write["card"]["value"]) in names)
        p = fsum(alias["p"] for alias in aliases)
        assert 0 <= p <= 1
        choices[key] = {"wave": key[0], "reader": key[1], "p": p, "alias": best["alias"], "card": best["card"],
                        "recorded_alias": recorded_alias}
    return choices


def cone_members(board, writes, root, positions, retained):
    indices, _ = cone(board, writes, positions[root])
    members = {card_key(board[index]) for index in indices}
    # A woken call that posted nothing can acquire a hypothetical card. Its
    # parents are still the recorded trigger cards, so it cannot wake a child.
    for wave, reader in retained.keys() - positions.keys():
        parents = trigger_parents(board, range(len(board)), wave, reader, writes[wave, reader]["triggers"])
        if parents and parents <= indices:
            members.add((wave, reader))
    return members


def board_subsets(board, writes, choices, cones, root, *, indicator=False):
    varying = {key: choice for key, choice in choices.items() if key != root}
    removed = set().union(*(cones.get(key, ()) for key in varying))
    remaining = [card for card in board if card_key(card) not in removed]
    order = {key: index for index, key in enumerate(writes)}
    ps = {key: float(choice["recorded_alias"]) if indicator else choice["p"]
          for key, choice in varying.items()}
    for size in range(len(varying) + 1):
        for active in combinations(varying, size):
            weight = prod(p if key in active else 1 - p for key, p in ps.items())
            if not weight:
                continue
            with_cards = remaining + [varying[key]["card"] for key in active]
            with_cards.sort(key=lambda card: (card["wave"], order.get(card_key(card), -1)))
            without_cards = [card for card in with_cards if card_key(card) not in cones[root]]
            yield weight, with_cards, without_cards


def credit_queries(tokenizer, rows, items, candidates, scores, *, check_indicator):
    queries, plans, reader_data = [], {}, {}
    old_edits = {(edit["episode"], edit["wave"], edit["reader"]): edit["scores"][1] for edit in scores["edits"]}
    for row in rows:
        episode = row["episode"]
        item = items[row["problem"]]
        board = row["waves"][-1]["board"]
        writes = row_writes(row)
        choices = reader_choices(candidates.get(episode, ()), writes)
        kept = dict(sorted(choices.items(), key=lambda entry: -entry[1]["p"])[:READER_LIMIT])
        positions = {card_key(card): index for index, card in enumerate(board)}
        roots = [key for key, write in writes.items() if write["posted"]]
        cones = {root: cone_members(board, writes, root, positions, kept) for root in roots}
        reader_data[episode] = {"woken": len(choices), "retained": len(kept),
                                "readers": [{**choice, "retained": key in kept} for key, choice in choices.items()]}
        known = {board_text(board, prime=True): scores["factual"][episode][1]}
        for root in roots:
            reduced = [card for card in board if card_key(card) not in cones[root]]
            known[board_text(reduced, prime=True)] = old_edits[(episode, *root)]
        pending = {}

        def enqueue(cards):
            rendered = board_text(cards, prime=True)
            if rendered in known:
                return known[rendered]
            if not aliases_on_board(item.answers, cards):
                return 0.
            if rendered not in pending:
                request = final_board_request(item, row, cards)
                actions, selection = sync_query(tokenizer, item, request, cards, len(queries))
                queries.append(actions)
                pending[rendered] = selection
            return pending[rendered]

        indicators = (False, True) if check_indicator else (False,)
        plans[episode] = {
            root: [[(weight, enqueue(with_cards), enqueue(without_cards))
                    for weight, with_cards, without_cards in board_subsets(
                        board, writes, kept, cones, root, indicator=indicator)] for indicator in indicators]
            for root in roots}
    return queries, plans, reader_data


def weighted_credit(log_scores, terms):
    def value(score):
        return probabilities(log_scores, score)[1] if isinstance(score, tuple) else score

    return fsum(weight * (value(factual) - value(reverted)) for weight, factual, reverted in terms)


def measure(tokenizer, trainer, rows, items, export, folder, scores, *, check_indicator):
    path = folder / "expected_credit.json"
    if path.is_file():
        return read(path)
    reader_scores = score_readers(tokenizer, trainer, rows, items, folder)
    queries, plans, reader_data = credit_queries(tokenizer, rows, items, reader_scores["candidates"], scores,
                                                 check_indicator=check_indicator)
    board_scores = a25.score_board_queries(trainer, export, queries, folder) if queries else {
        "log_scores": [], "gpu_seconds": 0., "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0}
    old = {(edit["episode"], edit["wave"], edit["reader"]): edit["scores"][1] for edit in scores["edits"]}
    outputs = []
    for row in rows:
        episode = row["episode"]
        factual = scores["factual"][episode][1]
        data = reader_data[episode]
        ps = {(r["wave"], r["reader"]): r["p"] for r in data["readers"]}
        for key, write in row_writes(row).items():
            expected = [weighted_credit(board_scores["log_scores"], terms) for terms in plans[episode].get(
                key, [[]] * (2 if check_indicator else 1))]
            outputs.append({"episode": episode, "problem": row["problem"], "action": write["call"]["action"],
                            "seed": write["call"]["seed"], "wave": key[0], "reader": key[1],
                            "recorded": factual - old[(episode, *key)] if write["posted"] else 0.,
                            "expected": expected[0], "indicator": expected[1] if check_indicator else None,
                            "p_r": ps.get(key), "W": data["woken"], "W_retained": data["retained"]})
        for call, credit in a22.answerer_actions(row, items[row["problem"]].answers, factual):
            outputs.append({"episode": episode, "problem": row["problem"], "action": call["action"],
                            "seed": call["seed"], "reader": None, "recorded": credit, "expected": credit,
                            "indicator": credit if check_indicator else None, "p_r": None, "W": data["woken"],
                            "W_retained": data["retained"]})
    result = {"outputs": outputs, "rollouts": reader_data, "scoring": board_scores,
              "reader_scoring": source(folder / "reader_probabilities.json"),
              "gpu_seconds": reader_scores["cost"]["gpu_seconds"] + board_scores["gpu_seconds"]}
    write_json(path, result)
    return result


def replay_update(step):
    import torch

    folder = OUT / "E5a" / f"update_{step}"
    if (folder / "summary.json").is_file():
        return
    started = monotonic()
    prior = SAVED_ADAPTERS / f"update_{step - 1}" if step > 1 else None
    saved = SAVED / f"update_{step}"
    rollout_path = saved / "rollout.json"
    old_path = saved / "scores.json"
    advantages_path = saved / "advantages.json"
    rows = read(rollout_path)["rows"]
    items = {item.id: item for item in a25.stage_d.train_items(dict.fromkeys(row["problem"] for row in rows))}
    tokenizer = tokenize_qwen()
    trainer = load_trainer(a25.QWEN, prior, resume_optimizer=False)
    trainer[0].eval()
    export = qwen_serving_adapter(prior) if prior else None
    try:
        measured = measure(tokenizer, trainer, rows, items, export, folder, read(old_path), check_indicator=True)
    finally:
        if export:
            rmtree(export)
        del trainer
        torch.cuda.empty_cache()

    recorded = {(row["episode"], row["action"], row["seed"]): row["advantage"]
                for row in read(advantages_path)["outputs"]}
    errors = []
    for output in measured["outputs"]:
        key = output["episode"], output["action"], output["seed"]
        saved_credit = recorded.pop(key)
        assert abs(output["recorded"] - saved_credit) <= 1e-6, key
        if output["W"] == 0:
            errors.append(abs(output["expected"] - saved_credit))
    assert not recorded and max(errors, default=0.) <= 1e-6
    write_json(folder / "summary.json", {"update": step, "rollouts": len(rows), "w_empty_outputs": len(errors),
               "w_empty_max_abs_difference": max(errors, default=0.), "gpu_seconds": monotonic() - started,
               "credit": source(folder / "expected_credit.json"), "rollout": source(rollout_path),
               "recorded_scores": source(old_path), "recorded_advantages": source(advantages_path),
               "rollout_adapter": source(prior / "adapter_model.safetensors") if prior else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=range(1, UPDATES + 1))
    args = parser.parse_args()
    replay_update(args.step)


if __name__ == "__main__":
    guarded(main)
