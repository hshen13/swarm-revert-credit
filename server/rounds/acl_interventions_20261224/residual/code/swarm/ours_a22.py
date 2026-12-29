"""Amendment 22 equal-step training on the Stage D swarm."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from os import environ
from shutil import rmtree
from time import monotonic

from . import alias_scoring
from . import ours_v4_train as stage_d
from .ours_a12 import load_trainer, minibatches, resident_engine, select_adapter
from .ours_a13 import QWEN, evaluate_rows
from .ours_a13_train import probe
from .ours_a16 import PROCESSOR
from .ours_a19_credit import magrpo_advantages
from .ours_a19_train import CAP, EVALUATIONS, UPDATES, collect
from .ours_a20 import score_aliases
from .ours_a21 import aliases_on_board
from .ours_a21_response import board_queries, optimize, probabilities, score_sequences
from .ours_a42 import OUT as ADAPTER_CHECK, qwen_serving_adapter
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json
from .scoring import qa_normalize
from .smoke_budget import gpu_holds

ARMS = ("S", "BL-MAGRPO-8")
OUT = ROOT / "results/train_a22" / QWEN
ADAPTERS = ROOT / "adapters/train_a22" / QWEN
AMENDMENT = ROOT / "amend/AMENDMENT_22_sync_removal_credit_training.md"
STEPS = 8


def synchronized_reward(answer, aliases, board):
    return int(answer is not None and qa_normalize(answer) in
               {qa_normalize(alias) for alias in aliases_on_board(aliases, board)})


def answerer_actions(row, aliases, factual):
    final = row["waves"][-1]
    return [(call, synchronized_reward(row["answer"], aliases, final["board"]) - factual if wave is final else 0.)
            for wave in row["waves"] for call in wave.get("answerer_samples", ())]


def sync_actions(row, aliases, factual, edits):
    actions = []
    for wave, write in stage_d.reader_writes(row):
        weight = factual - edits[wave["wave"], write["reader"]] if write["posted"] else 0.
        actions.append((write["call"], weight))
    return actions + answerer_actions(row, aliases, factual)


def magrpo_actions(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem"]].append(row)
    return {task: [(call, advantage) for row, advantage in zip(
        group, magrpo_advantages([row["em"] for row in group]), strict=True)
        for call in stage_d.all_calls(row)] for task, group in groups.items()}


def sync_scores(tokenizer, trainer, rows, items, export, folder, *, base=QWEN, memory=0.45, checkpoint=None):
    path = folder / "removals.json"
    if path.is_file():
        return read(path)
    queries, boards, edits, shared = board_queries(tokenizer, rows, items, include_empty_factual=True)
    def training_forward(boards):
        policy, _, _, pad = (trainer if trainer is not None else
                             load_trainer(base, checkpoint, resume_optimizer=False))
        return score_aliases(policy, pad, "right", boards, base=base)

    scored = alias_scoring.score(base, export, queries, folder, training_forward,
                                 resume_batches=True, memory=memory)
    log_scores = scored["log_scores"]
    result = {"factual": {key: probabilities(log_scores, query)[1] for key, query in boards.items()},
              "edits": [{"episode": key[0], "wave": key[1], "reader": key[2],
                         "s_sync": probabilities(log_scores, query)[1], "shared_children": sorted(shared[key])}
                        for key, query in edits.items()],
              "scoring": scored}
    write_json(path, result)
    return result


def sync_weights(rows, items, scored):
    edits = defaultdict(dict)
    for edit in scored["edits"]:
        edits[edit["episode"]][edit["wave"], edit["reader"]] = edit["s_sync"]
    weights = defaultdict(list)
    for row in rows:
        episode = row["episode"]
        weights[row["problem"]].extend(sync_actions(
            row, items[row["problem"]].answers, scored["factual"][episode], edits[episode]))
    return weights


def learn(trainer, rows, weights, *, base=QWEN, tasks=16):
    policy, optimizer, parameters, pad = trainer
    assert len(rows) == 4 * tasks and set(Counter(row["problem"] for row in rows).values()) == {4}
    calls = [call for _, batch in minibatches(rows, weights) for call, _ in batch]
    options = {"base": base} if base != QWEN else {}
    scores, cost = score_sequences(policy, pad, calls, tokenwise=True, **options)
    old = {id(call): ps for call, ps in zip(calls, scores, strict=True)}
    steps = optimize(policy, optimizer, parameters, pad, rows, weights, old, STEPS, **options)
    assert len(steps) == STEPS
    return steps, cost


def evaluate(engine, arm, step, *, out=OUT):
    items = stage_d.problems()
    dest = out / arm / f"evaluation_{step}"
    evaluate_rows(engine, dest / "ungated", items, train_answerer=True, triggered_relay=True)
    probe(engine, QWEN, items, dest / "injection_probe", dest / "ungated",
          train_answerer=True, triggered_relay=True)


def completed(arm, *, out=OUT):
    dest = out / arm
    return ((dest / f"update_{UPDATES}/summary.json").is_file()
            and all((dest / f"evaluation_{step}/injection_probe/summary.json").is_file()
                    for step in EVALUATIONS))


def remaining(arm):
    holds = gpu_holds(ROOT / "logs", f"train_a22_{QWEN}_{arm}_link*.log")
    return max(0, CAP - sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds) - 16)


def cell(arm, *, out=OUT, adapters=ADAPTERS, is_complete=completed, evaluate_checkpoint=evaluate,
         collect_rollout=collect, prepare_credit=None, amendment=22, benchmark=stage_d.MUSIQUE,
         learn_policy=learn, evaluation_steps=EVALUATIONS, run_name=None, seed_offset=0):
    import torch

    run_name = run_name or arm
    if benchmark != stage_d.MUSIQUE:
        from .ours_a25_train import evaluate_checkpoint as evaluate_heldout, grid_completed

        out = ROOT / "results/a27" / benchmark / QWEN if out == OUT else out
        adapters = ROOT / "adapters/train_a27" / benchmark / QWEN if adapters == ADAPTERS else adapters
        if evaluate_checkpoint is evaluate:
            evaluate_checkpoint = partial(evaluate_heldout, out=out, benchmark=benchmark)
        if is_complete is completed:
            is_complete = partial(grid_completed, out=out)
    if out != OUT:
        if is_complete is completed:
            is_complete = partial(completed, out=out)
        if evaluate_checkpoint is evaluate:
            evaluate_checkpoint = partial(evaluate, out=out)
    if is_complete(run_name):
        return
    assert read(ADAPTER_CHECK / QWEN / "summary.json")["passed"]
    assert read(ROOT / "results/train_a13" / QWEN / "padding.json")["passed"]
    dest, checkpoints = out / run_name, adapters / run_name
    done = max((step for step in range(1, UPDATES + 1)
                if (dest / f"update_{step}/summary.json").is_file()), default=0)
    prior = checkpoints / f"update_{done}" if done else None
    started = monotonic()
    limit = int(environ["SWARM_A22_LINK_SECONDS"])
    trainer = load_trainer(QWEN, prior, resume_optimizer=done < UPDATES)
    export = qwen_serving_adapter(prior) if prior else None
    engine = None

    def rollout_engine(step):
        result = resident_engine(QWEN, training=True, async_scheduling=False, logits_processors=[PROCESSOR])
        try:
            if export:
                select_adapter(result, export, step)
        except BaseException:
            result.close()
            raise
        return result

    try:
        if done in evaluation_steps:
            engine = rollout_engine(done)
            evaluate_checkpoint(engine, run_name, done)
        for step in range(done + 1, UPDATES + 1):
            if step > done + 1:
                last = read(dest / f"update_{step - 1}/summary.json")["training_gpu_seconds"]
                if monotonic() - started + last + 120 > limit:
                    return
            if engine is None:
                engine = rollout_engine(step - 1)
            options = {"benchmark": benchmark} if benchmark != stage_d.MUSIQUE else {}
            if run_name != arm:
                options.update(run_name=run_name, seed_offset=seed_offset)
            rollout = collect_rollout(engine, arm, step, out=out, answerer_samples=1, **options)
            rows = rollout["rows"]
            folder = dest / f"update_{step}"
            credit = {}
            if arm == "S" or prepare_credit is not None:
                tokenizer = engine.tokenizer
                engine.close()
                engine = None
                torch.cuda.empty_cache()
                items = {item.id: item for item in stage_d.train_items(
                    dict.fromkeys(row["problem"] for row in rows), benchmark)}
                if prepare_credit is not None:
                    weights, credit = prepare_credit(arm, tokenizer, trainer, rows, items, export, folder)
                else:
                    scored = sync_scores(tokenizer, trainer, rows, items, export, folder)
                    weights = sync_weights(rows, items, scored)
                    credit = {"gpu_seconds": scored["scoring"]["gpu_seconds"],
                              "removals": source(folder / "removals.json")}
            else:
                weights = magrpo_actions(rows)
            steps, old_cost = learn_policy(trainer, rows, weights)
            target = checkpoints / f"update_{step}"
            target.mkdir(parents=True, exist_ok=True)
            trainer[0].save_pretrained(target, safe_serialization=True)
            if step < UPDATES:
                torch.save(trainer[1].state_dict(), target / "optimizer.pt")
            seconds = (rollout["gpu_seconds"] + credit.get("gpu_seconds", 0) + old_cost["gpu_seconds"]
                       + sum(result["gpu_seconds"] for result in steps))
            write_json(folder / "summary.json", {"arm": run_name, "update": step, "credit": credit,
                       "rollout": source(folder / "rollout.json"), "training_gpu_seconds": seconds,
                       "optimizer_steps": steps, "old_policy_scoring": old_cost})
            print(f"Amendment {amendment} {run_name} update {step}: {len(steps)} optimizer steps, {seconds:.1f} training GPU s.",
                  flush=True)
            previous, export = export, qwen_serving_adapter(target)
            if engine is not None:
                select_adapter(engine, export, step)
            if previous:
                rmtree(previous, ignore_errors=True)
            if step > 1:
                (checkpoints / f"update_{step - 1}/optimizer.pt").unlink(missing_ok=True)
            if step in evaluation_steps:
                if engine is None:
                    engine = rollout_engine(step)
                evaluate_checkpoint(engine, run_name, step)
    finally:
        if engine is not None:
            engine.close()
        if export:
            rmtree(export, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "completed", "remaining"))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    if args.action == "completed":
        raise SystemExit(0 if completed(args.arm) else 1)
    if args.action == "remaining":
        print(remaining(args.arm))
    else:
        cell(args.arm)


if __name__ == "__main__":
    guarded(main)
