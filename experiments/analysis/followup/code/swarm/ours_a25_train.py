from collections import defaultdict
from functools import partial
from math import fsum
from . import alias_scoring, ours_a22 as a22
from .ours_a13 import QWEN
from .ours_a19_train import GROUP_SIZE, stage_d
from .ours_a20 import score_aliases
from .ours_a21_response import board_queries, probabilities
from .ours_a24 import partition
from .ours_v3 import read, source
from .runtime import write_json

GROUP_ARMS = ("F-GS", "F-GU")

UNGATED_ARMS = ("F-RU", "F-GU")

def score_board_queries(trainer, export, queries, folder):
    policy, _, _, pad = trainer
    return alias_scoring.score(QWEN, export, queries, folder, partial(score_aliases, policy, pad, "right"),
                               resume_batches=True)

def score_boards(tokenizer, trainer, rows, items, export, folder, *, include_edits, card_only=False):
    path = folder / "scores.json"
    if path.is_file():
        return read(path)
    queries, boards, edits, shared = board_queries(tokenizer, rows, items, include_empty_factual=True,
                                         include_edits=include_edits, card_only=card_only)
    scored = score_board_queries(trainer, export, queries, folder)
    scores = scored["log_scores"]
    result = {"factual": {episode: probabilities(scores, board) for episode, board in boards.items()},
              "edits": [{"episode": key[0], "wave": key[1], "reader": key[2],
                         "scores": probabilities(scores, board), "shared_children": sorted(shared[key])}
                        for key, board in edits.items()],
              "scoring": scored}
    write_json(path, result)
    return result

def group_advantages(rows, factual, score_index):
    groups = defaultdict(list)
    for row in rows:
        episode = row["episode"]
        groups[row["problem"]].append((episode, factual[episode][score_index]))
    weights = {}
    for group in groups.values():
        assert len(group) == GROUP_SIZE
        for episode, score in group:
            others = [value for peer, value in group if peer != episode]
            weights[episode] = score - fsum(others) / len(others)
    return weights

def advantages(arm, rows, items, scored):
    score_index = 0 if arm in UNGATED_ARMS else 1
    factual = scored["factual"]
    group = group_advantages(rows, factual, score_index) if arm in GROUP_ARMS else None
    edits = {(edit["episode"], edit["wave"], edit["reader"]): edit["scores"][score_index]
             for edit in scored["edits"]}
    weights = defaultdict(list)
    for row in rows:
        episode = row["episode"]
        for wave, write in stage_d.reader_writes(row):
            if group is not None:
                weight = group[episode]
            elif write["posted"]:
                weight = factual[episode][score_index] - edits[episode, wave["wave"], write["reader"]]
            else:
                weight = 0.
            weights[row["problem"]].append((write["call"], weight))
        weights[row["problem"]].extend(a22.answerer_actions(
            row, items[row["problem"]].answers, factual[episode][1]))
    return weights

def prepare_credit(arm, tokenizer, trainer, rows, items, export, folder, *, card_only=False):
    scored = score_boards(tokenizer, trainer, rows, items, export, folder,
                          include_edits=arm not in GROUP_ARMS, card_only=card_only)
    weights = advantages(arm, rows, items, scored)
    outputs, _ = partition(rows, [action for task in weights.values() for action in task])
    path = folder / "advantages.json"
    write_json(path, {"outputs": outputs})
    return weights, {"gpu_seconds": scored["scoring"]["gpu_seconds"], "scores": source(folder / "scores.json"),
                     "advantages": source(path), "reader_score": "ungated" if arm in UNGATED_ARMS else "s_sync",
                     "answerer_score": "s_sync"}
