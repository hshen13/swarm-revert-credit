"""Amendment 25 score-by-credit arms on the Amendment 22 training schedule."""

import argparse
from collections import defaultdict
from functools import partial
from math import fsum

from . import alias_scoring, ours_a22 as a22
from .ours_a13 import QWEN, evaluate_rows, row_file
from .ours_a19_train import CAP, EVALUATIONS, GROUP_SIZE, UPDATES, collect, stage_d
from .ours_a20 import score_aliases
from .ours_a21_response import board_queries, probabilities
from .substitute import repair_queries, repair_counts
from .ours_a24 import partition
from .ours_a25_cpu import OUT as A25, h300
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

OUT = A25 / "E4"
ADAPTERS = ROOT / "adapters/train_a25" / QWEN
ARMS = ("F-GS", "S-s2", "F-RU", "F-GU")
GROUP_ARMS = ("F-GS", "F-GU")
UNGATED_ARMS = ("F-RU", "F-GU")
SPLITS = ("dev50", "H300")
MODES = ("full", "wave1")
TOTAL_CAP = 24 * 3600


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
    if card_only or not include_edits:
        raise ValueError("F-RP requires the full S inventory")
    scores = scored["log_scores"]
    extra, selected, traces = repair_queries(tokenizer, rows, items, edits, shared)
    second = None
    if extra:
        second = score_board_queries(trainer, export, extra, folder / "replacement_only")
        if (second["scorer_stack"] != scored["scorer_stack"] or
                set(second["score_paths"]) != set(scored["score_paths"])):
            raise ValueError("mixed scorer paths or stacks")
    def edit_record(key, original):
        before = probabilities(scores, original)
        record = dict(episode=key[0], wave=key[1], reader=key[2],
                      shared_children=sorted(shared[key]), repair=traces[key],
                      scores=before, baseline_scores=None, delta_sync=0.)
        if key in selected:
            # The synced score uses complete aliases only. A substitute with
            # no matching value anywhere on its board still has zero weight
            # in the likelihood sum, regardless of the raw LM likelihood.
            after = probabilities(second["log_scores"], selected[key])
            if not any(selected[key][1]) and (before[1] != 0 or after[1] != 0):
                raise ValueError("ineligible board changed synchronized credit")
            record.update(scores=after, baseline_scores=before, delta_sync=after[1]-before[1])
        return record
    result = {"factual": {episode: probabilities(scores, board) for episode, board in boards.items()},
              "edits": [edit_record(k, b) for k, b in edits.items()],
              "scoring": scored, "repair_scoring": second}
    result["repair_counts"] = repair_counts(result["edits"])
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
    if arm != "F-RP" or card_only:
        raise ValueError("This deployment only implements F-RP")
    scored = score_boards(tokenizer, trainer, rows, items, export, folder,
                          include_edits=arm not in GROUP_ARMS, card_only=card_only)
    weights = advantages(arm, rows, items, scored)
    outputs, _ = partition(rows, [action for task in weights.values() for action in task])
    path = folder / "advantages.json"
    write_json(path, {"outputs": outputs})
    elapsed = scored["scoring"]["gpu_seconds"]
    if scored["repair_scoring"] is not None:
        elapsed += scored["repair_scoring"]["gpu_seconds"]
    return weights, {"gpu_seconds": elapsed, "scores": source(folder / "scores.json"),
                     "advantages": source(path), "reader_score": "ungated" if arm in UNGATED_ARMS else "s_sync",
                     "answerer_score": "s_sync", "repair_counts": scored["repair_counts"]}


def evaluate_checkpoint(engine, arm, step, *, out=OUT, benchmark=stage_d.MUSIQUE):
    dest = out / arm / f"evaluation_{step}"
    dev = stage_d.problems(benchmark)
    splits = {"dev50": dev}
    if benchmark == stage_d.MUSIQUE:
        splits["H300"] = h300()
    elif step == UPDATES:
        splits["H300"] = stage_d.heldout_problems(benchmark)
    options = {"train_answerer": True, "triggered_relay": True}
    for split, items in splits.items():
        full = dest / split / "full"
        evaluate_rows(engine, full, items, benchmark=benchmark, **options)
        final_seeds = {item.id: read(row_file(full, item))["waves"][-1]["answerer"]["seed"] for item in items}
        evaluate_rows(engine, dest / split / "wave1", items, benchmark=benchmark,
                      wave1_only=True, final_seeds=final_seeds, **options)
    if benchmark == stage_d.MUSIQUE:
        a22.probe(engine, QWEN, dev, dest / "injection_probe", dest / "dev50/full", **options)


def completed(arm, *, out=OUT):
    dest = out / arm
    return ((dest / f"update_{UPDATES}/summary.json").is_file()
            and all((dest / f"evaluation_{step}/{split}/{mode}/summary.json").is_file()
                    for step in EVALUATIONS for split in SPLITS for mode in MODES)
            and all((dest / f"evaluation_{step}/injection_probe/summary.json").is_file()
                    for step in EVALUATIONS))


def grid_completed(arm, *, out):
    dest = out / arm
    return ((dest / f"update_{UPDATES}/summary.json").is_file()
            and all((dest / f"evaluation_{step}/dev50/{mode}/summary.json").is_file()
                    for step in EVALUATIONS for mode in MODES)
            and all((dest / f"evaluation_{UPDATES}/H300/{mode}/summary.json").is_file() for mode in MODES))


def hold_seconds(pattern):
    return sum(int((stop - start).total_seconds()) + 1 for _, start, stop in gpu_holds(ROOT / "logs", pattern))


def remaining(arm):
    arm_used = hold_seconds(f"a25_e4_{arm}_link*.log")
    total_used = sum(hold_seconds(f"a25_e{index}.log") for index in (1, 2, 3)) + hold_seconds("a25_e4_*_link*.log")
    return max(0, min(CAP - arm_used, TOTAL_CAP - total_used) - 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "completed", "remaining"))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    arm = args.arm
    if args.action == "completed":
        raise SystemExit(0 if completed(arm) else 1)
    if args.action == "remaining":
        print(remaining(arm))
        return
    a22.cell(arm, out=OUT, adapters=ADAPTERS, is_complete=completed, evaluate_checkpoint=evaluate_checkpoint,
             collect_rollout=partial(collect, seed_offset=1000 if arm == "S-s2" else 0),
             prepare_credit=prepare_credit, amendment=25)


if __name__ == "__main__":
    guarded(main)
