"""I6 division-of-labour rollouts and Amendment 07 protocol smoke."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import islice
import json
from math import exp, log
import re
from statistics import mean
from time import monotonic

from .engine import Request
from .episodes import body, final_instruction
from .matharena_score import FAILURES, enforce_failure_limit, is_matharena, record_timeouts, score_answer
from .runtime import ROOT, SEED, guarded, write_json
from .scoring import parse, score_problem
from .smoke import qualified_engine
from .tasks import ARXIVMATH_TRAINING, load_problems, stable_seed

OUT = ROOT / "results/smoke_v2"
BASES = ("qwen35_9b", "gemma4_12b")
WIDTH = 16
WIDTHS = (2, 4, 8, 16)
CELLS = {
    "musique": ("dev", 50), "AIME26": ("smoke", 8), "HMMT26": ("smoke", 8),
    ARXIVMATH_TRAINING: ("dev", 30), "livecodebench": ("smoke", 8),
}
CARD_CAPS = {"T1": 128, "T2": 256, "T4": 256, "T5": 256}
SYSTEM = "Solve the task by following the instructions for your assigned role."
PLAN_FORMAT = (
    'Return only a JSON array of 1 to {width} objects. Each object must have exactly these keys: '
    '"id" (a unique short string), "instruction" (one instruction), "questions" '
    '(an array of 1 to 3 yes-or-no acceptance questions answerable from that part’s result alone). '
    'Make each part handle a distinct portion of the task. Plan the work without writing the final answer.'
)
QA_QUESTIONS = (
    "Does the card state a fact that comes from this evidence and is needed to answer the question?",
    "Does the card name a specific entity, date or number?",
)
CARD_OPEN, CARD_CLOSE = "<card>", "</card>"


class CardStop:
    def __init__(self, decode_piece, closing, limit):
        self.decode_piece = decode_piece
        self.closing = closing
        self.limit = limit
        self.trailing = ""
        self.scanned = 0
        self.open_at = None

    def first_forced_position(self, output_ids):
        # The ASCII delimiter can span token boundaries.
        if self.open_at is None:
            for i in range(self.scanned, len(output_ids)):
                window = self.trailing + self.decode_piece(output_ids[i])
                if CARD_OPEN in window:
                    self.open_at = i + 1
                    break
                self.trailing = window[-(len(CARD_OPEN) - 1):]
            self.scanned = len(output_ids)
        if self.open_at is not None:
            return self.open_at + self.limit
        return None

    def __call__(self, output_ids, logits):
        start = self.first_forced_position(output_ids)
        if start is not None:
            extra = len(output_ids) - start
            if 0 <= extra < len(self.closing):
                logits.fill_(-float("inf"))
                logits[self.closing[extra]] = 0
        return logits


@dataclass(frozen=True)
class Part:
    id: str
    instruction: str
    questions: tuple[str, ...]


def parse_plan(text, width=WIDTH):
    def object_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate plan field")
        return fields

    try:
        value = json.loads(text, object_pairs_hook=object_fields)
    except ValueError:
        return None
    if not isinstance(value, list) or not 1 <= len(value) <= width:
        return None
    parts = []
    ids = set()
    for entry in value:
        if not isinstance(entry, dict) or set(entry) != {"id", "instruction", "questions"}:
            return None
        key, instruction, questions = (entry[name] for name in ("id", "instruction", "questions"))
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", key) or key in ids:
            return None
        if not isinstance(instruction, str) or not instruction.strip() or not isinstance(questions, list):
            return None
        if not 1 <= len(questions) <= 3 or not all(isinstance(q, str) and q.strip().endswith("?") for q in questions):
            return None
        ids.add(key)
        parts.append(Part(key, instruction.strip(), tuple(q.strip() for q in questions)))
    return tuple(parts)


def plan_text(parts):
    return json.dumps([asdict(part) for part in parts], ensure_ascii=False, separators=(",", ":"))


def read_caps(base, dataset):
    source = "apps" if dataset == "livecodebench" else ARXIVMATH_TRAINING if dataset in ("AIME26", "HMMT26") else dataset
    path = ROOT / "plan/pilot/caps" / f"{base}.json"
    if path.is_file():
        for row in json.loads(path.read_text()).values():
            if isinstance(row, dict) and row.get("dataset") == source:
                return row["post_cap"], row["final_cap"], str(path.relative_to(ROOT))
    path = ROOT / "plan/smoke_caps" / base / f"{source}.json"
    row = json.loads(path.read_text())
    return row["swarm_post_cap"], row["swarm_final_cap"], str(path.relative_to(ROOT))


def request(problem, run, action, text, cap, **options):
    options.setdefault("system", SYSTEM)
    return Request(problem, f"I6:{run}:{problem}", action, text,
                   stable_seed(SEED, "I6", run, problem, action), cap, **options)


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def unpack_card(tokenizer, text, completion_tokens, limit):
    reasoning, start, rest = text.partition(CARD_OPEN)
    card, end, _ = rest.partition(CARD_CLOSE)
    ids = encode(tokenizer, card)
    if len(ids) > limit:
        card = tokenizer.decode(ids[:limit], skip_special_tokens=False)
    return {
        "card": card.strip(), "card_parsed": bool(start and end and card.strip() and CARD_OPEN not in card),
        "reasoning_tokens": min(completion_tokens, len(encode(tokenizer, reasoning))),
        "card_tokens": min(limit, len(ids)), "card_generated_tokens": len(ids), "card_cut": len(ids) > limit,
    }


def variants(tokenizer):
    groups = {}
    for word in ("yes", "no"):
        group = defaultdict(list)
        for form in (word, word.capitalize(), word.upper()):
            for prefix in ("", " ", "\n"):
                label = prefix + form
                tokens = encode(tokenizer, label)
                if len(tokens) == 1:
                    group[tokens[0]].append(label)
        if not group:
            raise ValueError(f"No one-token {word} variants")
        groups[word] = dict(group)
    assert not groups["yes"].keys() & groups["no"].keys()
    return groups


def odds(call, labels):
    scores, = call["token_logprobs"]
    def total(group):
        values = [scores[token] for token in group if token in scores]
        if values:
            largest = max(values)
            return largest + log(sum(exp(value - largest) for value in values))
        return None

    yes, no = (total(labels[word]) for word in ("yes", "no"))
    return yes - no if yes is not None and no is not None else None


def sigmoid(value):
    return 1.0 / (1.0 + exp(-value)) if value >= 0 else exp(value) / (1.0 + exp(value))


def batch(engine, queries, rows, phase):
    if not queries:
        return 0.0
    started = monotonic()
    calls = engine.generate(queries)
    seconds = monotonic() - started
    for call in calls:
        rows[call["problem"]]["phases"].setdefault(phase, []).append(call)
    return seconds


def check_attempts(engine, attempts, rows, run, labels, *, separate=False):
    queries = []
    for item, part, attempt in attempts:
        call = attempt["call"]
        for slot, question in enumerate(part.questions):
            suffix = f"\n[check] {question}\nAnswer (yes or no):"
            action = f"{call['action']}:{'judge' if separate else 'check'}:{slot}"
            if separate:
                text = body(item) + f"\nCard:\n{attempt['card']}" + suffix
                query = request(item.id, run, action, text, 1, temperature=0, logprobs=20)
            else:
                prefix = call["prompt_ids"] + call["completion_ids"]
                query = request(item.id, run, action, "", 1, input_ids=prefix + encode(engine.tokenizer, suffix),
                                temperature=0, logprobs=20)
            queries.append((attempt, query))

    phase = "separate_judge" if separate else "check"
    started = monotonic()
    calls = {}
    for call in engine.generate([query for _, query in queries]):
        calls[call["action"], call["problem"]] = call
        rows[call["problem"]]["phases"].setdefault(phase, []).append(call)
    seconds = monotonic() - started

    missing = [query for _, query in queries if odds(calls[query.action, query.problem], labels) is None]
    fallback = {}
    if missing:
        all_ids = tuple(token for group in labels.values() for token in group)
        retries = [replace(query, action=f"{query.action}:labels", seed=stable_seed(query.seed, "labels"),
                           logprobs=None, logprob_token_ids=all_ids) for query in missing]
        started = monotonic()
        for call in engine.generate(retries):
            fallback[call["action"].removesuffix(":labels"), call["problem"]] = call
            rows[call["problem"]]["phases"].setdefault(phase, []).append(call)
        seconds += monotonic() - started

    values = "judge_l_j" if separate else "l_j"
    for attempt, query in queries:
        key = query.action, query.problem
        value = odds(fallback.get(key, calls[key]), labels)
        if value is None:
            raise RuntimeError(f"vLLM omitted requested yes/no token probabilities for {key}")
        attempt.setdefault(values, []).append(value)
        timings = "judge_check_seconds" if separate else "probe_check_seconds"
        attempt.setdefault(timings, []).append(calls[key]["wall_seconds"] +
                                               (fallback[key]["wall_seconds"] if key in fallback else 0.0))
    return seconds


def slots(parts, width=WIDTH):
    if not 1 <= len(parts) <= width:
        raise ValueError(f"{len(parts)} parts cannot be assigned to width {width}")
    return [parts[slot % len(parts)] for slot in range(width)]


def part_prompt(item, plan, part, evidence=None):
    prompt = (body(item) + f"\nPlan:\n{plan}\n\n"
              f"Assigned part {part.id}: {part.instruction}\n")
    if evidence is not None:
        prompt += f"\nYour evidence share:\n{evidence}\n"
    return (prompt + f"\nWork through this part, then write a concise result between {CARD_OPEN} and "
            f"{CARD_CLOSE}. Use at most {CARD_CAPS[item.task]} tokens in the card. End with {CARD_CLOSE}.")


def rollout(engine, problems, attempt_cap, merge_cap, run, *, width=WIDTH, compare=True, judge_limit=200, tools=None,
            batch_parts=False):
    items = {item.id: item.policy_input() for item in problems}
    rows = {
        item.id: {"problem": item.id, "phases": {}, "attempts": [], "part_rounds": 1, "plan_status": "pending",
                  "slot_assignment": {}}
        for item in problems
    }
    phase_seconds = Counter()
    plans, hands = {}, {}
    for item in items.values():
        if item.task == "T1":
            shares = tuple(share for share in item.policy_evidence(4) if share)
            if len(shares) > width:
                raise ValueError(f"T1 has {len(shares)} evidence shares, exceeding width {width}")
            hands[item.id] = shares
            plans[item.id] = tuple(
                Part(str(i + 1), f"Extract facts from evidence share {i + 1} that help answer the question.", QA_QUESTIONS)
                for i in range(len(shares))
            )
            rows[item.id]["plan_status"] = "given"

    if len(plans) < len(items):
        plan_format = PLAN_FORMAT.format(width=width)
        if tools:
            plan_format += tools.plan_instruction
        for retry in range(3):
            requests = [request(item.id, run, f"plan:{retry}", body(item) + "\n" + plan_format, merge_cap, logprobs=0)
                        for item in items.values() if item.id not in plans]
            phase_seconds["plan"] += batch(engine, requests, rows, "plan")
            for query in requests:
                plan_call = rows[query.problem]["phases"]["plan"][-1]
                parts = parse_plan(plan_call["text"], width)
                if parts:
                    if tools:
                        parts = tuple(replace(part, questions=tools.questions) for part in parts)
                    plans[query.problem] = parts
                    rows[query.problem]["plan_status"] = "parsed"
                plan_call["plan_parsed"] = parts is not None
            if len(plans) == len(items):
                break
        for key in items.keys() - plans.keys():
            questions = tools.questions if tools else ("Does the card provide a concrete result for the assigned task?",)
            plans[key] = (Part("1", "Solve the task and summarize the result for the merger.", questions),)
            rows[key]["plan_status"] = "fallback"

    for key, parts in plans.items():
        rows[key]["plan_text"] = plan_text(parts)
        rows[key]["parts"] = [asdict(part) for part in parts]

    labels = variants(engine.tokenizer)
    selected = {}
    todo = {item.id: tuple(enumerate(plans[item.id])) for item in items.values()}
    all_attempts = []
    for turn in (1, 2):
        if not todo:
            break
        phase = f"parts:{turn}"
        assignments = []
        tool_runs = {}
        part_requests = []
        for key, parts in todo.items():
            item = items[key]
            assigned = slots(parts, width)
            rows[key]["slot_assignment"][turn] = [part.id for _, part in assigned]
            tally = Counter()
            queries = []
            for slot, (index, part) in enumerate(assigned, 1):
                tally[index] += 1
                card_cap = CARD_CAPS[item.task]
                evidence = hands[item.id][index] if item.id in hands else None
                prompt = part_prompt(item, rows[item.id]["plan_text"], part, evidence)
                query = request(item.id, run, f"part:{index + 1}:{turn}:{tally[index]}", prompt, attempt_cap,
                                stop_text=CARD_CLOSE, logprobs=0,
                                card_token_limit=card_cap if card_cap < attempt_cap else None)
                queries.append(query)
                assignments.append((item, index, part, tally[index], slot, query.action))
            if tools:
                seconds, runs = tools.run(engine, queries, rows, phase)
                phase_seconds[phase] += seconds
                tool_runs.update(runs)
            elif batch_parts:
                part_requests.extend(queries)
            else:
                phase_seconds[phase] += batch(engine, queries, rows, phase)
        if part_requests:
            phase_seconds[phase] += batch(engine, part_requests, rows, phase)
        calls = {(key, call["action"]): call for key, row in rows.items() for call in row["phases"].get(phase, ())}
        attempts = []
        for item, index, part, sample, slot, action in assignments:
            tool_run = tool_runs.get((item.id, action))
            call = tool_run["last"] if tool_run else calls[item.id, action]
            attempt = {
                "part_id": part.id, "position": index, "round": turn, "sample": sample, "slot": slot, "call": call,
                **unpack_card(engine.tokenizer, call["text"], call["completion_tokens"], CARD_CAPS[item.task]),
                "sampling_logprob_sum": sum(call["sample_logprobs"]), "kept": False,
            }
            if tool_run:
                attempt.update(actions=tool_run["actions"], tool_requests=tool_run["tool_requests"],
                               docids_opened=tool_run["docids_opened"], tool_seconds=tool_run["tool_seconds"],
                               sampling_logprob_sum=tool_run["sampling_logprob_sum"],
                               reasoning_tokens=attempt["reasoning_tokens"] + tool_run["prior_completion_tokens"])
            rows[item.id]["attempts"].append(attempt)
            attempts.append((item, part, attempt))
        phase_seconds["check"] += check_attempts(engine, attempts, rows, run, labels)
        for item, _, attempt in attempts:
            attempt["s0"] = sigmoid(mean(attempt["l_j"]))
            key = item.id, attempt["position"]
            prior = selected.get(key)
            if prior is None or attempt["s0"] > prior["s0"]:
                selected[key] = attempt
        all_attempts.extend(attempts)
        if turn == 1:
            redo = {}
            for key, parts in todo.items():
                eligible = [(index, part) for index, part in parts if selected[key, index]["s0"] < 0.5]
                if eligible:
                    redo[key] = eligible
                    rows[key]["part_rounds"] = 2
            todo = redo

    merge_requests, references = [], []
    for item in items.values():
        line = body(item) + f"\nPlan:\n{rows[item.id]['plan_text']}\n"
        cards = []
        for index, part in enumerate(plans[item.id]):
            attempt = selected[item.id, index]
            attempt["kept"] = True
            cards.append(f"Part {part.id}:\n{attempt['card']}")
        prompt = line + "\nKept cards:\n" + "\n\n".join(cards)
        prompt += "\n\nCombine the cards' results to answer the task. " + final_instruction(item.task)
        merge_requests.append(request(item.id, run, "merge", prompt, merge_cap, logprobs=0))
        if compare:
            if tools:
                prompt = body(item) + "\n" + final_instruction(item.task)
                references.append(request(item.id, run, "reference", prompt, attempt_cap, logprobs=0))
            else:
                prompt = body(item, all_evidence=True) if item.task == "T1" else line
                prompt += "\nDo the parts one by one, then answer the task. " + final_instruction(item.task)
                references.append(request(item.id, run, "reference", prompt, len(cards) * attempt_cap + merge_cap))
    phase_seconds["merge"] += batch(engine, merge_requests, rows, "merge")
    pipeline_calls = [call for row in rows.values() for calls in row["phases"].values() for call in calls]
    phase_seconds["pipeline"] = max(call["end"] for call in pipeline_calls) - min(
        call["start"] for call in pipeline_calls)
    if compare:
        if tools:
            seconds, results = tools.run(engine, references, rows, "reference", reference=True)
            phase_seconds["reference"] += seconds
            for (key, _), result in results.items():
                rows[key]["reference_tools"] = {field: result[field]
                                                  for field in ("tool_requests", "docids_opened", "tool_seconds")}
            phase_seconds["tool_cpu"] += sum(a["tool_seconds"] for row in rows.values() for a in row["attempts"])
        else:
            phase_seconds["reference"] += batch(engine, references, rows, "reference")
    if judge_limit:
        phase_seconds["separate_judge"] += check_attempts(
            engine, all_attempts[:judge_limit], rows, run, labels, separate=True)

    assert len({c["seed"] for row in rows.values() for calls in row["phases"].values() for c in calls}) == sum(
        len(calls) for row in rows.values() for calls in row["phases"].values())
    for row in rows.values():
        row["distinct_attempts"] = [len({attempt["call"]["text"] for attempt in row["attempts"]
                                         if attempt["position"] == index})
                                    for index in range(len(row["parts"]))]
        for attempt in row["attempts"]:
            # Calls are kept once, under their phase, for exact token replay.
            attempt["action"] = attempt.pop("call")["action"]
    return list(rows.values()), dict(phase_seconds), labels


def score_rows(rows, problems, base, path):
    counts = defaultdict(Counter)
    for row, item in zip(rows, problems, strict=True):
        for phase in ("merge", "reference"):
            if phase not in row["phases"]:
                continue
            text = row["phases"][phase][0]["text"]
            answer = parse(text, item.task)
            if is_matharena(item):
                result = score_answer(answer, item, counts[phase])
                em = f1 = float(result.equal)
                parsed = result.parsed
                if result.failure:
                    record_timeouts(path, base, item.id, f"I6-{phase}",
                                    f"{row['phases'][phase][0]['episode']}:{phase}",
                                    [answer] if result.failure == "timeout" else [],
                                    other_failures=[] if result.failure == "timeout" else [(result.failure, answer)])
            else:
                em, f1 = score_problem(answer, item)
                parsed = answer is not None
            row[phase] = {"answer": answer, "em": em, "f1": f1, "parsable": parsed}
    return {phase: {key: count[key] for key in ("answers", *FAILURES)} for phase, count in counts.items()}


def smoke(base, dataset, width, repeats):
    directory = OUT / "protocol" / base / dataset / f"b{width}"
    pending = [(repeat, directory / f"repeat{repeat}.json") for repeat in repeats]
    pending = [(repeat, path) for repeat, path in pending if not path.is_file()]
    if not pending and ((directory / "width.json").is_file() or 0 not in repeats):
        return
    split, count = CELLS[dataset]
    problems = list(islice(load_problems(dataset, split), count))
    assert len(problems) == count
    attempts, merge, cap_source = read_caps(base, dataset)
    card_processors = ["swarm.ours_v2_card_stop:CardLimitProcessor"] if attempts > CARD_CAPS[problems[0].task] else None
    context = 40960 if problems[0].task == "T1" else 65536
    engine = qualified_engine(base, prefix_cache=True, text_stops=True, max_context=context,
                              record_token_timing=True, logprobs_mode="processed_logprobs",
                              logits_processors=card_processors)
    try:
        for repeat, path in pending:
            assert engine.reset_cache()
            prior_judged = 0
            if repeat == 0:
                for previous in directory.parents[1].glob(f"*/b{WIDTH}/repeat0.json"):
                    saved = json.loads(previous.read_text())
                    if saved["task"] == problems[0].task:
                        prior_judged += sum("judge_l_j" in attempt
                                            for row in saved["rows"] for attempt in row["attempts"])
            rows, seconds, labels = rollout(engine, problems, attempts, merge, f"{base}:{dataset}:b{width}:{repeat}",
                                            width=width,
                                            judge_limit=max(0, 200 - prior_judged) if repeat == 0 and width == WIDTH else 0)
            started = monotonic()
            checker = score_rows(rows, problems, base, path) if repeat == 0 else {}
            write_json(path, {"base": base, "dataset": dataset, "task": problems[0].task, "split": split,
                              "width": width, "repeat": repeat, "attempt_cap": attempts, "merge_cap": merge,
                              "cap_source": cap_source, "phase_seconds": seconds, "labels": labels, "rows": rows,
                              "load_seconds": engine.load_seconds, "scoring_seconds": monotonic() - started,
                              "matharena": checker, "inference_stack": engine.stack})
            for counts in checker.values():
                enforce_failure_limit(counts, path)
            print(path.relative_to(ROOT), "phase seconds", seconds, flush=True)
        probe_width(engine, directory, base, dataset, width)
    finally:
        engine.close()


def probe_width(engine, directory, base, dataset, slot_width=WIDTH):
    """Measure g for each observed width on one representative planned task."""
    zero = directory / "repeat0.json"
    path = directory / "width.json"
    if not zero.is_file() or path.is_file():
        return
    planned = {}
    for row in json.loads(zero.read_text())["rows"]:
        calls = [call for call in row["phases"]["parts:1"] if ":segment:" not in call["action"]]
        planned.setdefault(len(calls), calls)
    output = {}
    for width, stretch in sorted(planned.items()):
        output[width] = []
        for repeat in range(3):
            matched = {}
            widths = ("one", "team") if repeat != 1 else ("team", "one")
            for mode in widths:
                assert engine.reset_cache()
                subset = stretch[:1] if mode == "one" else stretch
                requests = [
                    request(saved["problem"], f"g:{base}:{dataset}:b{slot_width}:{width}:{repeat}:{mode}",
                            saved["action"], "", 128, input_ids=saved["prompt_ids"], min_tokens=128)
                    for saved in subset
                ]
                calls = engine.generate(requests)
                matched[mode] = {
                    "seconds_per_step": (max(c["last_token_time"] for c in calls)
                                         - min(c["first_token_time"] for c in calls)) / 127,
                    "calls": [{key: c[key] for key in ("seed", "prompt_tokens", "cached_prompt_tokens",
                                                      "completion_tokens", "wall_seconds", "gpu_seconds")}
                              for c in calls],
                }
            output[width].append(matched)
    write_json(path, {"model": base, "dataset": dataset, "width": slot_width, "widths": output,
                      "inference_stack": engine.stack})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=BASES)
    parser.add_argument("dataset", choices=CELLS)
    # The first detached ticket predates Amendments 07a and 07b. Its arguments can
    # retain their original label while the entry point uses the amended width.
    parser.add_argument("queued_width", nargs="?", type=int, choices=(1, *WIDTHS), default=WIDTH)
    parser.add_argument("--repeat", type=int, choices=range(3), action="append")
    args = parser.parse_args()
    if args.queued_width != WIDTH and (args.base, args.dataset) != ("qwen35_9b", "musique"):
        parser.error("Only Qwen T1 runs the smaller width curve")
    width = WIDTH if args.queued_width == 1 else args.queued_width
    if width < 4:
        parser.error("T1 uses four evidence shares, so width two is ineligible")
    print("I6 protocol", args.base, args.dataset, f"B={width}", flush=True)
    smoke(args.base, args.dataset, width, args.repeat or range(3))


if __name__ == "__main__":
    guarded(main)
