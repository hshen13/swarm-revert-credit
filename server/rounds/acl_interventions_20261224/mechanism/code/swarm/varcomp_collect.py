"""Collect A17/A19 board interventions and readouts on development items."""
import argparse
from dataclasses import asdict, replace
import json
from os.path import commonprefix
from random import Random
from statistics import median
from time import monotonic

import numpy as np

from .credit import RoundReplay, replay_round
from .derived_setup import read
from .engine import Request
from .episodes import Episode, agent_prompt, aggregate_prompt, body, board_text, post_system
from .matharena_score import FAILURES, enforce_failure_limit, is_matharena, record_timeouts, require_gold, score_answer
from .pilot_seed import PLAN, dev
from .pilot_training import BASES, TASKS, structure_settings
from .prepare_data import RAW, json_rows
from .runtime import ROOT, SEED, guarded, write_json
from .scoring import score_problem
from .smoke import TASK_CONTEXT, qualified_engine
from .tasks import stable_seed
from .varcomp_metrics import BOARDS, CHAIN_TYPES, READOUTS, board_design

OUT = ROOT / "results/varcomp"
APPS_REFERENCE_SOURCE = RAW / "apps_train.jsonl"


def cell_timing_path(folder):
    # The original per-base timing files were collected on T1.
    return (folder.parent if folder.name == "T1" else folder) / "timing.json"


def apps_references(problems, source=APPS_REFERENCE_SOURCE):
    selected_ids = {problem.id for problem in problems}
    references = {}
    for row in json_rows(source):
        problem_id = f"apps:{row['id']}"
        if problem_id in selected_ids and row["solutions"]:
            solutions = json.loads(row["solutions"])
            if solutions:
                references[problem_id] = solutions[0]
    return references


def phase_record(rows):
    return {"batch_size": len(rows), "wall_seconds": rows[0]["batch_wall_seconds"],
            "decode_seconds": max(row["decode_seconds"] or 0 for row in rows),
            **{key: sum(row[key] for row in rows)
               for key in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}}


def call_record(row, keep_prompt=False):
    excluded = {"text", "completion_ids", "inference_stack"}
    if not keep_prompt:
        excluded.add("prompt_ids")
    return {key: value for key, value in row.items() if key not in excluded}


def fit_board(engine, episode, board, make_requests, rng):
    board = list(board)
    was_cut = False
    while True:
        episode.posts = board
        requests = make_requests(episode)
        if all(len(engine.input_ids(request)) + request.cap <= engine.max_context for request in requests):
            return board, requests, was_cut
        if not board:
            raise ValueError(f"A17 task {episode.task.id} exceeds the model context with an empty board")
        board.pop(rng.randrange(len(board)))
        was_cut = True


def sample_chains(engine, problem, settings, seed, chain_types=CHAIN_TYPES):
    task = problem.policy_input()
    episodes = [Episode(task, chain, replace(settings, seed=stable_seed(seed, "posts")))
                for chain in range(len(chain_types))]
    hands = task.policy_evidence(settings.agents)
    rngs = [Random(stable_seed(seed, chain, "write")) for chain in range(len(episodes))]
    elapsed, calls, cuts = [], [], 0
    final_posts, earlier_rounds = [], []
    for round_index in range(1, settings.rounds + 1):
        def post_requests(episode):
            return [episode.request(f"post:{round_index}:{agent}", agent_prompt(episode, hands, round_index, agent),
                                    settings.post_cap, system=post_system(episode))
                    for agent in range(settings.agents)]

        requests = []
        for episode, rng in zip(episodes, rngs, strict=True):
            _, entries, cut = fit_board(engine, episode, episode.posts, post_requests, rng)
            requests.extend(entries)
            cuts += cut
        rows = engine.generate(requests)
        elapsed.append(phase_record(rows))
        elapsed[-1]["distinct_posts_by_chain"] = []
        calls.extend(rows)
        for chain, (episode, rng, chain_type) in enumerate(zip(episodes, rngs, chain_types, strict=True)):
            start = chain * settings.agents
            chain_rows = rows[start:start + settings.agents]
            elapsed[-1]["distinct_posts_by_chain"].append(len({tuple(row["completion_ids"]) for row in chain_rows}))
            posts = [(round_index, agent, row["text"]) for agent, row in enumerate(chain_rows)]
            if chain_type == "half":
                rng.shuffle(posts)
            if round_index < settings.rounds:
                prior = tuple(episode.posts)
                written = {post[1] for post in posts if chain_type == "keep_all" or rng.random() < 0.5}
                episode.posts.extend(post for post in posts if post[1] in written)
                earlier_rounds.append((round_index, chain, prior, posts, written))
            else:
                final_posts.append(posts)
    return episodes, final_posts, earlier_rounds, elapsed, calls, cuts


def direct_prompt(episode):
    return (body(episode.task) + "\nBoard:" + board_text(episode.posts)
            + "\nGive only the final answer, with no reasoning.")


def likelihood_request(engine, episode, gold_tokens, action):
    # vLLM emits one token with prompt log probabilities. Its logit is
    # produced by the same prefill pass and its sampled value is unused.
    request = episode.request(action, direct_prompt(episode), 1)
    return replace(request, input_ids=[*engine.input_ids(request), *gold_tokens],
                   temperature=0.0, prompt_score_tokens=len(gold_tokens))


def score_earlier_boards(engine, episodes, earlier_rounds, gold_tokens, seed):
    requests, records = [], []
    for round_index, chain, prior, posts, written in earlier_rounds:
        episode = replace(episodes[chain])
        variants = [(None, written), *((post[1], written ^ {post[1]}) for post in posts)]
        for changed, included in variants:
            board = [*prior, *(post for post in posts if post[1] in included)]
            action = f"gold_likelihood:{round_index}:{changed}"
            rng = Random(stable_seed(seed, chain, action, "context-drop"))
            kept, fitted, cut = fit_board(engine, episode, board,
                                         lambda source: [likelihood_request(engine, source, gold_tokens, action)], rng)
            requests.extend(fitted)
            records.append({"round": round_index, "chain": chain, "chain_type": CHAIN_TYPES[chain],
                            "changed_post": f"{chain}:{round_index}:{changed}" if changed is not None else None,
                            "written": changed in written if changed is not None else None,
                            "post_ids": [f"{chain}:{r}:{j}" for r, j, _ in kept], "cut": cut})
    rows = engine.generate(requests)
    original = {}
    for record, row in zip(records, rows, strict=True):
        key = (record["chain"], record["round"])
        likelihood = row["prompt_suffix_log_likelihood"]
        if record["changed_post"] is None:
            original[key] = likelihood
        record.update(likelihood=likelihood, original_likelihood=original[key], call=call_record(row))
    return records, phase_record(rows) if rows else None


def measure_task(engine, problem, settings, gold_tokens, seed, result_path=None):
    episodes, final_posts, earlier_rounds, turn_times, posts, cuts = sample_chains(engine, problem, settings, seed)
    boards, priming, teachers, replays = [], [], [], []
    for chain, (episode, posts_of_round) in enumerate(zip(episodes, final_posts, strict=True)):
        draw_seed = stable_seed(seed, chain, "hadamard")
        design, columns, flips = board_design(settings.agents, np.random.default_rng(draw_seed))
        for index, mask in enumerate(design):
            subset = [post for post in posts_of_round if mask[post[1]] == 1]
            board_episode = Episode(episode.task, chain * BOARDS + index, episode.settings)
            order = list(episode.posts) + subset
            cut_rng = Random(stable_seed(seed, chain, index, "context-drop"))
            def final_requests(source):
                return [source.request("aggregate", aggregate_prompt(source), settings.final_cap),
                        likelihood_request(engine, source, gold_tokens, "gold_likelihood")]

            kept, requests, cut = fit_board(engine, board_episode, order, final_requests, cut_rng)
            readout, teacher = requests
            priming.append(replace(readout, action="board_prefill", cap=1, temperature=0.0,
                                   seed=stable_seed(readout.seed, "board_prefill")))
            teachers.append(teacher)
            prior = tuple(post for post in kept if post[0] < settings.rounds)
            current = tuple(post for post in kept if post[0] == settings.rounds)
            original = replace(episode, settings=settings, board_history={settings.rounds: prior})
            replay = RoundReplay(problem, original, current, {})
            replays.extend([replay] * READOUTS)
            boards.append({"chain": chain, "chain_type": CHAIN_TYPES[chain], "board": index,
                           "inclusion": (mask == 1).astype(int).tolist(), "hadamard_columns": columns,
                           "hadamard_flips": flips, "design_seed": draw_seed,
                           "post_ids": [f"{chain}:{r}:{j}" for r, j, _ in kept],
                           "cut": cut})
            cuts += cut

    prefills = engine.generate(priming)
    outcomes = replay_round(engine, settings.rounds, replays, stable_seed(seed, "readouts"))
    likelihoods = engine.generate(teachers)
    earlier, earlier_time = score_earlier_boards(engine, episodes, earlier_rounds, gold_tokens, seed)
    checker = {"answers": 0}
    failures = []
    all_readouts = []
    for index, (board, pref, teacher) in enumerate(zip(boards, prefills, likelihoods, strict=True)):
        members = outcomes[index * READOUTS:(index + 1) * READOUTS]
        reads = []
        for replay in members:
            call, = replay.calls
            if is_matharena(problem):
                scored = score_answer(replay.answer, problem, checker)
                exact, parsed = scored.equal, scored.parsed
                if scored.failure:
                    failures.append((scored.failure, replay.answer))
            else:
                exact, _ = score_problem(replay.answer, problem)
                parsed = replay.answer is not None
            reads.append({"chain_type": board["chain_type"], "correct": bool(exact),
                          "parsable": parsed, "call": call_record(call)})
            all_readouts.append(call)
        distinct = len({tuple(replay.calls[0]["completion_ids"]) for replay in members})
        board.update(readouts=reads, distinct_readouts=distinct, prefill=call_record(pref, keep_prompt=True),
                     likelihood=teacher["prompt_suffix_log_likelihood"], likelihood_call=call_record(teacher))
    if failures and result_path is not None:
        record_timeouts(result_path, engine.key, problem.id, "I5-varcomp", str(seed),
                        [answer for failure, answer in failures if failure == "timeout"],
                        other_failures=[event for event in failures if event[0] != "timeout"])
    return {"task": problem.id, "seed": seed, "boards": boards, "earlier_boards": earlier,
            "post_calls": [dict(call_record(row), chain_type=CHAIN_TYPES[int(row["episode"].rsplit(":", 1)[1])])
                           for row in posts],
            "inference_stack": posts[0]["inference_stack"],
            "board_cuts": cuts, "phases": {"rounds": turn_times, "board_prefill": phase_record(prefills),
                                            "readout": phase_record(all_readouts),
                                            "likelihood": phase_record(likelihoods), "earlier_likelihood": earlier_time},
            "unparsable_readouts": sum(not row["parsable"] for board in boards for row in board["readouts"]),
            "checker": checker}


def timing_sweep(engine, problem, settings, result):
    prompts = [row["prefill"]["prompt_ids"] for row in result["boards"][:BOARDS]]
    common = commonprefix(prompts)
    tokens = max(2, round(median(row["call"]["completion_tokens"] for board in result["boards"]
                                 for row in board["readouts"])))
    tokens = min(settings.final_cap, tokens)
    seed = stable_seed(settings.seed, "variance-timing")
    repetitions = []
    for repeat in range(3):
        def requests(phase, prompt_ids, cap, min_tokens=0):
            return [Request(problem.id, f"variance-timing:{repeat}", phase, "",
                            stable_seed(seed, repeat, phase, i), cap, input_ids=ids, min_tokens=min_tokens)
                    for i, ids in enumerate(prompt_ids)]

        engine.reset_cache()
        _, _, _, round_times, _, _ = sample_chains(engine, problem, settings, stable_seed(seed, repeat), ("half",))
        prefill, decode = {}, {}
        for count in (1, BOARDS):
            engine.reset_cache()
            if common:
                engine.generate(requests(f"prefix:{count}", [common], 1), temperature=0.0)
            batch = engine.generate(requests(f"prefill:{count}", prompts[:count], 1), temperature=0.0)
            prefill[str(count)] = phase_record(batch)
        for count in (1, BOARDS, BOARDS * READOUTS):
            indices = [i * BOARDS // count for i in range(count)]
            batch = engine.generate(requests(f"readouts:{count}", [prompts[i] for i in indices], tokens, tokens))
            decode[str(count)] = phase_record(batch)
        c_chain = sum(row["wall_seconds"] for row in round_times) + prefill["1"]["wall_seconds"] + decode["1"]["wall_seconds"]
        c_board = (prefill[str(BOARDS)]["wall_seconds"] - prefill["1"]["wall_seconds"]) / (BOARDS - 1)
        sizes = (1, BOARDS, BOARDS * READOUTS)
        c_read = float(np.polyfit(sizes, [decode[str(size)]["decode_seconds"] for size in sizes], 1)[0])
        repetitions.append({"c_chain": c_chain, "c_board": c_board, "c_read": c_read,
                            "rounds": round_times, "prefill": prefill, "decode": decode})
    return {"task": problem.id, "seed": seed, "fixed_decode_tokens": tokens, "repeats": repetitions,
            "times": {key: median(row[key] for row in repetitions) for key in ("c_chain", "c_board", "c_read")}}


def collect(model, task, max_tasks, time_slice, finish_cell_on_deadline=False):
    if task == "T2":
        require_gold()
    cap = read(PLAN / "caps" / f"{model}.json")[task]
    dataset = cap["dataset"]
    task_seed = stable_seed(SEED, dataset, "variance-tasks")
    problems = dev(dataset)
    Random(task_seed).shuffle(problems)
    selected = problems[:max_tasks]
    references = apps_references(selected) if task == "T4" else {}
    output = OUT / model / task
    timing_path = cell_timing_path(output)
    settings = structure_settings(cap, "I5", stable_seed(SEED, dataset, "variance-chains"))
    design = {"model": model, "task": task, "dataset": dataset,
              "amendments": ["05a", "05a2"], "chain_types": CHAIN_TYPES,
              "task_seed": task_seed, "task_ids": [item.id for item in selected], "settings": asdict(settings)}
    if task == "T4":
        design["gold_reference_source"] = str(APPS_REFERENCE_SOURCE.relative_to(ROOT))
    write_json(output / "design.json", design)
    deadline = monotonic() + time_slice
    engine = qualified_engine(model, prefix_cache=True, max_context=TASK_CONTEXT[task])
    checker_counts = {"answers": 0}
    by_problem = {}
    longest_task = 0.0
    try:
        for index, problem in enumerate(selected):
            path = output / f"task_{index:03d}.json"
            if path.is_file():
                result = read(path)
                assert result["task"] == problem.id
            else:
                started = monotonic()
                if started + longest_task >= deadline:
                    if finish_cell_on_deadline:
                        write_json(output / "complete.json", {"tasks_checked": index, "stop_reason": "gpu_budget_share"})
                    return
                gold = references.get(problem.id) if task == "T4" else (
                    problem.answers[0] if problem.answers else problem.reference)
                gold_tokens = engine.tokenizer.encode(gold, add_special_tokens=False) if gold else []
                if not gold_tokens or len(gold_tokens) > 64:
                    result = {"task": problem.id, "skipped": "over_64_tokens" if gold_tokens else "no_gold_answer"}
                else:
                    result = measure_task(engine, problem, settings, gold_tokens,
                                          stable_seed(task_seed, problem.id, "variance-sample"), path)
                result["wall_seconds"] = monotonic() - started
                write_json(path, result)
            longest_task = max(longest_task, result.get("wall_seconds", 0.0))
            for key, count in result.get("checker", {}).items():
                checker_counts[key] = checker_counts.get(key, 0) + count
            problem_failures = sum(result.get("checker", {}).get(kind, 0) for kind in FAILURES)
            if problem_failures:
                by_problem[problem.id] = problem_failures
            enforce_failure_limit(checker_counts, output, by_problem)
            if "boards" in result and not timing_path.is_file():
                write_json(timing_path, timing_sweep(engine, problem, settings, result))
        write_json(output / "complete.json", {"tasks_checked": len(selected), "stop_reason": "task_limit"})
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=BASES)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--tasks", type=int, choices=range(1, 201), default=200, metavar="COUNT")
    parser.add_argument("--time-slice", type=int, choices=range(1, 6601), required=True, metavar="SECONDS")
    parser.add_argument("--finish-cell-on-deadline", action="store_true")
    args = parser.parse_args()
    collect(args.model, args.task, args.tasks, args.time_slice, args.finish_cell_on_deadline)


if __name__ == "__main__":
    guarded(main)
