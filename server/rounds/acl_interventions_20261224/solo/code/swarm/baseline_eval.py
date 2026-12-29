"""Evaluate stage 2B baselines and freeze untrained vote misses."""
import argparse
from collections import Counter
from itertools import islice
from time import monotonic

from .derived_setup import read
from .matharena_score import enforce_failure_limit
from .out_of_reach import missed_vote
from .pilot_seed import OUT as SEED_RESULTS, PLAN
from .pilot_training import BASES, TASKS, structure_settings
from .runtime import ROOT, SEED, guarded, write_json
from .smoke import TASK_CONTEXT, collect, qualified_engine
from .tasks import load_problems, scorable_t2_tests, stable_seed

OUT = ROOT / "results/baselines"
SUBSETS = ROOT / "plan/out_of_reach"
UNTRAINED = ("I0", "I0-think", "I0-think-long", "I1", "I1-tok", "I2", "I3", "I4", "I5", "I5-nc", "I0-share")
EVAL_BATCH = 32


def batches(items):
    stream = iter(items)
    while batch := list(islice(stream, EVAL_BATCH)):
        yield batch


def evaluation_sets(task, caps):
    if task == "T2":
        return scorable_t2_tests()
    if task == "T1":
        return caps["dataset"], "hiddenbench"
    return ("livecodebench",)


def parts(path):
    return (ROOT / source for source in read(path)["parts"])


def sum_evaluation(paths):
    values = []
    matharena = Counter()
    stack = None
    calls = cuts = 0
    for path in paths:
        run = read(path)
        current_stack = run["inference_stack"]
        if stack is None:
            stack = current_stack
        else:
            assert stack == current_stack
        n = len(run["episodes"])
        values.append((n, run["summary"]))
        matharena.update(run["summary"].get("matharena", {}))
        for episode in run["episodes"]:
            calls += len(episode["calls"])
            cuts += sum(call["finish"] == "length" for call in episode["calls"])
    total = sum(n for n, _ in values)
    result = {name: sum(n * cell[name] for n, cell in values) / total
              for name in ("em", "f1", "parsable", "mean_episode_completion_tokens")}
    for name in ("completion_tokens", "prompt_tokens", "cached_prompt_tokens", "wall_seconds", "gpu_seconds"):
        result[name] = sum(cell[name] for _, cell in values)
    result["cut"] = cuts / calls
    result["unparsable"] = 1 - result["parsable"]
    result.update({name: sum(cell.get(name, 0.0) for _, cell in values)
                   for name in ("load_seconds", "evaluation_seconds")})
    if matharena:
        result["matharena"] = dict(matharena)
    return {"problems": total, "summary": result, "inference_stack": stack,
            "parts": [str(path.relative_to(ROOT)) for path in paths]}


def evaluation(model, dataset, split, settings, folder, adapter=None, frozen_workers=False, reuse=None,
               deadline=None):
    manifest = folder / "evaluation.json"
    if manifest.is_file():
        record = read(manifest)
        enforce_failure_limit(record["summary"].get("matharena"), manifest)
        return record
    if reuse is not None:
        record = {**sum_evaluation([reuse]), "reused_pilot": True}
        write_json(manifest, record)
        enforce_failure_limit(record["summary"].get("matharena"), manifest)
        return record
    paths = []
    engine = None
    try:
        for index, batch in enumerate(batches(load_problems(dataset, split))):
            path = folder / f"batch_{index:04d}.json"
            paths.append(path)
            if path.is_file():
                continue
            if deadline is not None and monotonic() >= deadline:
                return None
            load_seconds = 0.0
            if engine is None:
                context = TASK_CONTEXT[batch[0].task]
                engine = qualified_engine(model, prefix_cache=True, max_context=context, adapter_path=adapter)
                load_seconds = engine.load_seconds
            collect(engine, batch, settings, path, frozen_workers=frozen_workers, job_load_seconds=load_seconds)
        record = sum_evaluation(paths)
        write_json(manifest, record)
        enforce_failure_limit(record["summary"].get("matharena"), manifest)
        return record
    finally:
        if engine is not None:
            engine.close()


def untrained_folder(model, task, dataset, arm):
    return OUT / model / task / "untrained" / dataset / arm


def untrained(model, task, dataset, arm, caps, deadline=None):
    settings = structure_settings(caps, arm, stable_seed(SEED, task, dataset, "baseline-test"))
    if arm == "I0-share" and dataset != caps["dataset"]:
        raise ValueError("I0-share uses the trainable T1 benchmark's evidence split")
    pilot_result = SEED_RESULTS / model / dataset / f"{arm}.json"
    reuse = pilot_result if task == "T2" and pilot_result.is_file() else None
    return evaluation(model, dataset, "test", settings, untrained_folder(model, task, dataset, arm),
                      reuse=reuse, deadline=deadline)


def freeze_vote_misses(model, task, dataset):
    folder = untrained_folder(model, task, dataset, "I1-tok")
    manifest = folder / "evaluation.json"
    destination = SUBSETS / model / task / f"{dataset}.json"
    if destination.is_file():
        return
    from .prepare_data import hash_file

    paths = list(parts(manifest))
    misses = []
    count = 0
    problems = iter(load_problems(dataset, "test"))
    for path in paths:
        run = read(path)
        assert run["settings"]["arm"] == "I1-tok"
        samples = run["settings"]["vote_samples"]
        for row in run["episodes"]:
            item = next(problems)
            if missed_vote(item, row, samples):
                misses.append(item.id)
            count += 1
    assert next(problems, None) is None
    write_json(destination, {"model": model, "training_task": task, "dataset": dataset, "test_problems": count,
                             "problem_ids": sorted(misses), "vote_manifest_sha256": hash_file(manifest),
                             "vote_parts_sha256": {str(path.relative_to(ROOT)): hash_file(path) for path in paths}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("untrained", "freeze"))
    parser.add_argument("model", choices=BASES)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("dataset")
    parser.add_argument("--arm", choices=UNTRAINED)
    parser.add_argument("--time-slice", type=int, choices=range(1, 6601), metavar="SECONDS")
    args = parser.parse_args()
    caps = read(PLAN / "caps" / f"{args.model}.json")[args.task]
    if not caps["eligible"] or args.dataset not in evaluation_sets(args.task, caps):
        parser.error("Select an eligible base, task and registered evaluation set")
    if args.phase == "freeze":
        freeze_vote_misses(args.model, args.task, args.dataset)
    elif args.arm is not None:
        assert (ROOT / "results/preflight" / f"{args.model}.json").is_file()
        deadline = monotonic() + args.time_slice if args.time_slice is not None else None
        complete = untrained(args.model, args.task, args.dataset, args.arm, caps, deadline=deadline)
        print("complete" if complete else "resume", flush=True)
    else:
        parser.error("Untrained evaluation requires a structure")


if __name__ == "__main__":
    guarded(main)
