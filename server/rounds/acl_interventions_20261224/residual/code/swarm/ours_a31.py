"""Amendment 31 inference, vote and token accounting on OAI-Math."""

from dataclasses import dataclass, replace
import json
from math import floor
from pathlib import Path
from random import Random
from statistics import median
from time import monotonic

from .engine import Request
from .episodes import Episode, Settings, agent_prompt, aggregate_prompt, body, final_instruction, post_system
from .matharena_score import compare_batch
from .ours_a29_data import OUT, SEED, SPLIT
from .runtime import ROOT
from .scoring import parse
from .tasks import TaskInput, stable_seed

SW = "SW-16×30min"
VOTE = "VOTE-16×30min"
LONG = "LT-30min"
SHORT = "LT-32k"
SHORT_THINKING_CAP = 32768
CHEAP = ("I0", "I0-think", "I5")
ARMS = (SW, VOTE, LONG, SHORT)
AGENTS = 16
ROUNDS = 4
POST = 1024
AGGREGATOR = 8192
CONTEXT = 262144
RESULTS = ROOT / "results/a31"
REPAIRED_RESULTS = RESULTS / "a32"
REPAIRED_ITEMS = OUT / "a32"
REPAIRED_LABELS = OUT / "a32_labels.json"
T2_SETTINGS = ROOT / "plan/pilot/caps/qwen35_9b.json"


@dataclass(frozen=True)
class Item:
    task: TaskInput
    gold: str
    verified: bool
    split: str


def items(split, *, directory=OUT, manifest=SPLIT):
    metadata = json.loads(Path(manifest).read_text())
    verified = {f"oai_math:{family}:{index:02}": paper["verified"]
                for family, papers in metadata[split].items() for index, paper in enumerate(papers, 1)}
    rows = [json.loads(line) for line in (directory / f"{split}.jsonl").read_text().splitlines()]
    return [Item(TaskInput(row["id"], row["task"], row["question"], (), ()),
                 row["answers"][0], verified[row["id"]], split) for row in rows]


def validation_blocks(rows):
    order = list(rows)
    Random(SEED).shuffle(order)
    return [order[start:start + 10] for start in range(0, len(order), 10)]


def calibrated_caps(v16, v1):
    if min(v16, v1) <= 0:
        raise ValueError("Calibration needs positive per-stream decode rates")
    c = 1024 * floor((1800 - 8192 / v16) * v16 / (4 * 1024)) - 1024
    long = min(245760, 1024 * floor(1800 * v1 / 1024))
    if c <= 0 or long <= 0:
        raise ValueError("Measured rates leave no thinking tokens under the registered caps")
    return {"c": c, "L": long, "v16": v16, "v1": v1}


def decode_rate(call):
    seconds = call["decode_seconds"]
    if seconds is None or seconds <= 0 or call["completion_tokens"] < 2:
        raise ValueError(f"Missing decode timing for {call['action']}")
    return (call["completion_tokens"] - 1) / seconds


class TokenLimits:
    """Stop private thinking and the visible continuation inside one generation."""

    def __init__(self, closer, opener, stop, thinking, visible):
        self.closer, self.opener, self.stop = closer, opener, stop
        self.thinking, self.visible = thinking, visible
        self.checked = 0
        self.closed_at = None

    def __call__(self, output_ids, logits):
        length = len(output_ids)
        forced = None
        if self.closed_at is None:
            for index in range(self.checked, length):
                if output_ids[index] == self.closer:
                    self.closed_at = index
                    break
            self.checked = length
        if self.closed_at is None:
            if length >= self.thinking:
                forced = self.closer
        elif length - self.closed_at - 1 >= self.visible:
            forced = self.stop
        else:
            logits[self.opener] = float("-inf")
            logits[self.closer] = float("-inf")
        if forced is not None:
            logits.fill_(float("-inf"))
            logits[forced] = 0
        return logits


def delimiter(tokenizer, string):
    token, = tokenizer.encode(string, add_special_tokens=False)
    return token


def split_completion(ids, closer, stops):
    if ids and ids[-1] in stops:
        ids = ids[:-1]
    if closer not in ids:
        return ids, []
    end = ids.index(closer)
    return ids[:end], ids[end + 1:]


def annotate_calls(engine, requests, rows):
    closer = delimiter(engine.tokenizer, "</think>")
    for request, row in zip(requests, rows, strict=True):
        ids = row["completion_ids"]
        thinking, visible = (split_completion(ids, closer, engine.stops) if row["thinking"] else
                             ([], ids[:-1] if ids and ids[-1] in engine.stops else ids))
        thinking_cap = request.thinking_token_limit if request is not None else None
        visible_cap = request.visible_token_limit if request is not None else None
        row.update(text=engine.tokenizer.decode(visible, skip_special_tokens=False),
                   thinking_text=engine.tokenizer.decode(thinking, skip_special_tokens=False),
                   thinking_tokens=len(thinking), visible_tokens=len(visible),
                   thinking_cap=thinking_cap, visible_cap=visible_cap,
                   thinking_cut=thinking_cap is not None and len(thinking) >= thinking_cap,
                   visible_cut=visible_cap is not None and len(visible) >= visible_cap)
        row["cut"] = bool(row["thinking_cut"] or row["visible_cut"] or row["finish"] == "length")
        if thinking_cap is not None and (len(thinking) > thinking_cap or len(visible) > visible_cap):
            raise RuntimeError(f"Token cap exceeded for {request.problem}/{request.action}")
    return rows


def generate(engine, requests):
    assert len({request.seed for request in requests}) == len(requests)
    return annotate_calls(engine, requests, engine.generate(requests))


def capped(request, thinking, visible):
    return replace(request, cap=thinking + visible + 2, thinking=True,
                   thinking_token_limit=thinking, visible_token_limit=visible)


def swarm_episode(task):
    return Episode(task, 0, Settings("I5", agents=AGENTS, rounds=ROUNDS, post_cap=POST, seed=SEED))


def post_requests(episode, wave, thinking):
    return [capped(episode.request(f"{SW}:{wave}:{agent}",
                                   agent_prompt(episode, ("",) * AGENTS, wave, agent) +
                                   r" If you propose a final answer, put it in \boxed{...}.",
                                   POST, system=post_system(episode)), thinking, POST)
            for agent in range(AGENTS)]


def reference_request(task, arm, index, thinking, visible):
    return capped(Request(task.id, task.id, f"{arm}:{index}", body(task) + "\n" + final_instruction(task.task),
                          stable_seed(SEED, task.id, arm, index), 0, adapter=False), thinking, visible)


def calibrate(engine, task, visible):
    started = monotonic()
    # The sealed point estimate supplies the starting cap for this unscored round.
    round_one = generate(engine, post_requests(swarm_episode(task), 1, 20480))
    single = generate(engine, [reference_request(task, "calibration", 0, AGGREGATOR, visible)])
    return {**calibrated_caps(median(map(decode_rate, round_one)), decode_rate(single[0])),
            "problem": task.id, "calls": round_one + single, "seconds": monotonic() - started,
            "inference_stack": engine.stack, "model_load_seconds": engine.load_seconds}


def comparisons(pairs, compare=compare_batch):
    # Bound the sandbox wall budget per group of comparisons.
    return [result for offset in range(0, len(pairs), 4) for result in compare(pairs[offset:offset + 4])]


def majority_answer(answers, compare=compare_batch):
    """Find the largest MathArena equivalence class, in sample order."""
    candidates = [answer for answer in answers if answer is not None]
    parsed = comparisons([(answer, answer) for answer in candidates], compare)
    indices = [i for i, result in enumerate(parsed) if result.parsed and not result.failure]
    pairs = [(i, j) for j in indices for i in indices if i < j]
    matches = comparisons([(candidates[j], candidates[i]) for i, j in pairs], compare)
    same = {(i, j) for (i, j), result in zip(pairs, matches, strict=True) if result.equal}
    groups = {}
    for index in indices:
        representative = next((i for i in groups if (i, index) in same), index)
        groups[representative] = groups.get(representative, 0) + 1
    best = max(groups, key=groups.get) if groups else None
    return (candidates[best] if best is not None else None,
            {"parsable_votes": len(indices), "class_sizes": list(groups.values()),
             "checker_failures": sum(result.failure is not None for result in parsed + matches)})


def summarize_calls(stages):
    calls = [call for stage in stages for call in stage]
    return {"completion_tokens": sum(call["completion_tokens"] for call in calls),
            "depth": sum(max(call["completion_tokens"] for call in stage) for stage in stages),
            "thinking_tokens": sum(call["thinking_tokens"] for call in calls),
            "prompt_tokens": sum(call["prompt_tokens"] for call in calls),
            "cached_prompt_tokens": sum(call["cached_prompt_tokens"] for call in calls),
            "wall_seconds": max(call["sequence_end"] for call in calls) -
            min(call["sequence_start"] for call in calls),
            "calls": len(calls), "capped_calls": sum(call["cut"] for call in calls),
            "distinct_outputs": [len({tuple(call["completion_ids"]) for call in stage}) for stage in stages]}


def score_item(item, arm, stages, board_rounds=0):
    stats = summarize_calls(stages)
    answers = [parse(call["text"], item.task.task) for call in stages[-1]]
    started = monotonic()
    if arm == VOTE:
        answer, vote = majority_answer(answers)
    else:
        answer, = answers
        vote = None
    score = compare_batch([(answer, item.gold)])[0] if answer is not None else None
    first_on_board = None
    board_failures = 0
    for wave, rows in enumerate(stages[:board_rounds], 1):
        candidates = [value for call in rows if (value := parse(call["text"], item.task.task)) is not None]
        checked = comparisons([(candidate, item.gold) for candidate in candidates])
        board_failures += sum(result.failure is not None for result in checked)
        if any(result.equal for result in checked):
            first_on_board = wave
            break
    return {**stats, "problem": item.task.id, "arm": arm, "verified": item.verified,
            "answer": answer, "correct": bool(score and score.equal), "parsed": bool(score and score.parsed),
            "checker_failure": score.failure if score else None, "vote": vote,
            "board_checker_failures": board_failures, "first_on_board": first_on_board,
            "checker_seconds": monotonic() - started, "stages": stages}


def swarm(engine, item, caps, visible):
    episode = swarm_episode(item.task)
    stages = []
    for wave in range(1, ROUNDS + 1):
        rows = generate(engine, post_requests(episode, wave, caps["c"]))
        episode.posts.extend((wave, agent, row["text"]) for agent, row in enumerate(rows))
        stages.append(rows)
    final = episode.request(f"{SW}:aggregate", aggregate_prompt(episode), visible)
    stages.append(generate(engine, [capped(final, AGGREGATOR, visible)]))
    return score_item(item, SW, stages, ROUNDS)


def references(engine, batch, arm, caps, visible):
    count = AGENTS if arm == VOTE else 1
    if arm == VOTE and len(batch) != 1:
        raise ValueError("VOTE runs one problem at a time")
    thinking = {VOTE: 4 * caps["c"] + 4096, LONG: caps["L"], SHORT: SHORT_THINKING_CAP}[arm]
    requests = [reference_request(item.task, arm, index, thinking, visible)
                for item in batch for index in range(count)]
    outputs = generate(engine, requests)
    return [score_item(item, arm, [outputs[index * count:(index + 1) * count]])
            for index, item in enumerate(batch)]
