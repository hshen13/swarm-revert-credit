"""Amendment 09 I7 reader waves and one-agent references on MuSiQue."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json
import re

from .engine import Request
from .episodes import Episode, Settings, body, final_instruction
from .ours_v2 import Part, QA_QUESTIONS, check_attempts, sigmoid
from .ours_v2 import request as v2_request
from .runtime import ROOT, SEED, guarded, write_json
from .scoring import parse, qa_normalize, score_problem
from .smoke import qualified_engine
from .tasks import load_problems, stable_seed

OUT = ROOT / "results/smoke_v3"
PLAN = ROOT / "plan/smoke_v3.json"
CELLS = {"qwen35_9b": (2, 4, 8, 16), "gemma4_12b": (4, 16)}
REFERENCES = ("no_thinking", "default", "long_thinking")
READER_CAP, ANSWER_CAP, MAX_WAVES = 64, 32, 4
PROMPTS = {
    "system": "Solve the task by following the instructions for your assigned role.",
    "reader": (
        'Report one fact from your share that is needed to answer the question given the board. '
        'Copy one complete sentence verbatim from your share, and choose a short answer span inside it. '
        'If you have nothing new to add, write NONE. Otherwise write only two lines:\n'
        'ANSWER: <short span>\nQUOTE: "<one sentence copied from the share>"'
    ),
    "answerer": (
        'Use the board to answer the question. Write only ANSWER: <shortest answer span> '
        'if the board has enough information, or MORE if you need more information.'
    ),
    "final": 'Use the board to answer the question. Write only ANSWER: <shortest answer span>.',
    "reference_default_suffix": "\nDo the parts one by one, then answer the task. ",
}
GRID_PROMPTS = {
    "reader_no_board": PROMPTS["reader"].replace(" given the board", ""),
    "reader_think": "First write brief reasoning on its own lines. Then end with the requested card or NONE.",
    "final_think": (
        "Use the board to answer the question. Reason briefly, then end with "
        "ANSWER: <shortest answer span> on its own line."
    ),
    "plan": "Write the sub-questions needed to answer the question, in order, one per line.",
    "probe": QA_QUESTIONS[0],
}


@dataclass(frozen=True)
class Switches:
    board: str = "on"
    check: str = "quote"
    reader: str = "short"
    answerer: str = "early"
    attempts: int = 1
    plan: str = "none"
    probe: str = "off"
    vote: str = "off"
    reader_cap: int = READER_CAP


BASE_SWITCHES = Switches()
CARD = re.compile(r'ANSWER:[ \t]*(?P<answer>[^\r\n]+)\r?\nQUOTE:[ \t]*"(?P<quote>[^\r\n]+)"')
ANSWER = re.compile(r"ANSWER:[ \t]*\S[^\r\n]*", flags=re.IGNORECASE)
CALL_FIELDS = (
    "action", "text", "seed", "cap", "thinking", "temperature", "finish", "prompt_tokens",
    "cached_prompt_tokens", "completion_tokens", "start", "end", "sequence_start", "sequence_end",
    "first_token_time", "last_token_time", "wall_seconds", "gpu_seconds", "decode_seconds", "preemptions",
)


def read(path):
    return json.loads(path.read_text())


def source(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path.read_bytes()).hexdigest()}


def problems():
    items = list(islice(load_problems("musique", "dev"), 50, 100))
    assert len(items) == 50
    return items


def prepare():
    items = problems()
    widths = sorted(set().union(*CELLS.values()))
    allocation = {}
    for width in widths:
        shares = [p.policy_input().policy_evidence(width) for p in items]
        allocation[width] = {
            "share_counts": dict(Counter(map(len, shares))),
            "empty_share_counts": dict(Counter(sum(not share.strip() for share in row) for row in shares)),
        }
    references = {}
    for base in CELLS:
        pilot = ROOT / f"results/pilot/seed/{base}/musique/I0.json"
        cap_file = pilot if pilot.is_file() else ROOT / f"plan/smoke_caps/{base}/musique.json"
        cap_record = read(cap_file)
        single_cap = cap_record["settings"]["final_cap"] if pilot.is_file() else cap_record["single_final_cap"]
        repeat = ROOT / f"results/smoke_v2/protocol/{base}/musique/b16/repeat0.json"
        repeat_record = read(repeat)
        default_caps = {row["phases"]["reference"][0]["cap"] for row in repeat_record["rows"]}
        default_cap, = default_caps
        references[base] = {
            "no_thinking_cap": single_cap, "cap_provisional": not pilot.is_file(),
            "default_cap": default_cap, "long_thinking_cap": 8192,
            "cap_source": source(cap_file), "default_source": source(repeat),
        }
    plan = {
        "items": [p.id for p in items], "reference_settings": references, "prompts": PROMPTS,
        "allocations": allocation, "widths": CELLS, "reader_cap": READER_CAP, "answerer_cap": ANSWER_CAP,
        "max_reader_waves": MAX_WAVES, "development_data": source(ROOT / "data/musique/dev.jsonl"),
    }
    if PLAN.is_file():
        assert read(PLAN) == json.loads(json.dumps(plan)), "The Amendment 09 plan is already frozen"
    else:
        write_json(PLAN, plan)
    print(json.dumps(allocation, sort_keys=True), flush=True)


def check_card(text, evidence, seen):
    text = text.strip()
    if text == "NONE":
        return "none", None
    match = CARD.fullmatch(text)
    if match is None:
        return "format", None
    card = {key: value.strip() for key, value in match.groupdict().items()}
    answer, quote = qa_normalize(card["answer"]), qa_normalize(card["quote"])
    if not quote or quote not in evidence:
        return "quote_outside_share", card
    if not answer or answer not in quote:
        return "answer_outside_quote", card
    if (answer, quote) in seen:
        return "duplicate", card
    seen.add((answer, quote))
    return "posted", card


def check_answer(text):
    text = text.strip()
    return parse(text, "T1") if ANSWER.fullmatch(text) else None


def board_text(board):
    return "".join(f'\n\nReader {card["reader"] + 1}\n' + (
        card["raw"] if "raw" in card else f'ANSWER: {card["answer"]}\nQUOTE: "{card["quote"]}"')
                   for card in board)


def make_request(item, width, wave, role, text, cap, prompts):
    action = f"wave:{wave}:{role}"
    return Request(item.id, f"I7:{width}:{item.id}", action, text,
                   stable_seed(SEED, "I7", width, item.id, action), cap, system=prompts["system"])


def compact(call):
    details = {key: call[key] for key in CALL_FIELDS if key in call}
    details.setdefault("sequence_start", call["start"])
    details.setdefault("sequence_end", call["end"])
    return details


def reader_card(text, thinking):
    if not thinking:
        return text.strip()
    lines = text.strip().splitlines()
    if lines and lines[-1].strip() == "NONE":
        return "NONE"
    for index in reversed(range(len(lines))):
        if lines[index].startswith("ANSWER:"):
            return "\n".join(lines[index:]).strip()
    return text.strip()


def answering_vote(outputs, thinking):
    votes, counts = {}, Counter()
    for call in outputs:
        value = call["text"].strip()
        if thinking and value:
            value = value.splitlines()[-1].strip()
        answer = check_answer(value)
        if answer is not None or value == "MORE":
            key = qa_normalize(answer) if answer is not None else None
            votes.setdefault(key, answer)
            counts[key] += 1
    return votes[max(counts, key=counts.get)] if counts else None


def check_wave(engine, task, queries, outputs, slots, switches, prompts, seen, stop, labels):
    writes, candidates = [], []
    for (number, _, evidence), call in zip(slots, outputs, strict=True):
        value = reader_card(call["text"], switches.reader == "think")
        status, card = check_card(value, evidence, set())
        if value != "NONE" and switches.check == "none":
            card = {**(card or {"answer": "", "quote": ""}), "raw": value}
            status = "posted"
        write = {"reader": number, "check": status, "card": card, "used": not stop, "call": compact(call)}
        writes.append(write)
        if status == "posted":
            candidates.append((write, call))
    probes = {"phases": {}}
    if switches.probe == "on" and not stop:
        part = Part("card", "", (prompts["probe"],))
        attempts = [(task, part, {**write["card"], "card": write["card"]["quote"], "call": call})
                    for write, call in candidates
                    if (qa_normalize(write["card"]["answer"]), qa_normalize(write["card"]["quote"])) not in seen]
        check_attempts(engine, attempts, {task.id: probes}, queries[0].episode, labels)
        log_odds = {attempt["call"]["action"]: attempt["l_j"][0] for _, _, attempt in attempts}
        for write, call in candidates:
            if (value := log_odds.get(call["action"])) is not None:
                score = sigmoid(value)
                write["probe_s0"] = score
                write["probe_log_odds"] = value
                if score < 0.5:
                    write["check"] = "probe_rejected"
    additions, novelty = [], False
    active_seen = seen.copy() if stop else seen
    for write, _ in candidates:
        if write["check"] != "posted":
            continue
        card = write["card"]
        key = (qa_normalize(card["answer"]), qa_normalize(card["quote"])) if switches.check == "quote" else card["raw"]
        if key in active_seen and switches.check == "quote":
            write["check"] = "duplicate"
        elif not stop:
            additions.append({**card, "reader": write["reader"]})
            novelty |= key not in active_seen
            active_seen.add(key)
    return writes, additions, novelty, [compact(call) for call in probes["phases"].get("check", ())]


def episode_waves(engine, item, width, prompts, switches=BASE_SWITCHES, labels=None):
    task = item.policy_input()
    share_count = width // switches.attempts
    shares = task.policy_evidence(share_count)
    assert len(shares) == share_count and any(shares)
    prefix = body(task)
    plan_call = None
    if switches.plan == "hops":
        raw, = engine.generate([make_request(task, width, 0, "plan", prefix + "\n" + prompts["plan"], 96, prompts)])
        plan_call = compact(raw)
        prefix += "\n\nSub-questions:\n" + plan_call["text"].strip()
    readers = [(number, f"{prefix}\nYour evidence:\n{share}", qa_normalize(share))
               for _ in range(switches.attempts) for number, share in enumerate(shares) if share.strip()]
    reader_prompt = prompts["reader" if switches.board == "on" else "reader_no_board"]
    if switches.reader == "think":
        reader_prompt += "\n" + prompts["reader_think"]
    reader_cap = 192 if switches.reader == "think" else switches.reader_cap
    last_wave = MAX_WAVES if switches.board == "on" else 1
    board, seen, waves = [], set(), []
    answer, finished_reading = None, False
    for wave in range(1, last_wave + 2):
        before = f"\n\nBoard:{board_text(board)}\n\n"
        final = wave == last_wave + 1 or finished_reading
        slots = [] if final else readers
        queries = [
            make_request(task, width, wave,
                         f"reader:{number}" if switches.attempts == 1 else f"reader:{number}:{slot}",
                         start + (before if switches.board == "on" else "\n\n") + reader_prompt,
                         reader_cap, prompts)
            for slot, (number, start, _) in enumerate(slots)
        ]
        reasoning = final and switches.answerer == "final"
        if final or (wave > 1 and switches.answerer == "early"):
            instruction = prompts["final_think" if reasoning else "final" if final else "answerer"]
            votes = 5 if switches.vote == "on" else 1
            queries.extend(make_request(task, width, wave, "answerer" if votes == 1 else f"answerer:{vote}",
                                        prefix + before + instruction, 256 if reasoning else ANSWER_CAP, prompts)
                           for vote in range(votes))
        outputs = yield queries
        readouts = [compact(call) for call in outputs[len(slots):]]
        distinct_readouts = len({call["text"] for call in readouts})
        readout = readouts[0] if readouts else None
        if readout is not None:
            answer = answering_vote(readouts, reasoning)
        stop = answer is not None or final
        writes, additions, novelty, probe_calls = check_wave(
            engine, task, queries, outputs[:len(slots)], slots, switches, prompts, seen, stop, labels)
        for write, call in zip(writes, outputs[:len(slots)], strict=True):
            if "sample_logprobs" in call:
                write["call"].update({key: call[key] for key in ("prompt_ids", "completion_ids", "sample_logprobs")})
        board.extend({**card, "wave": wave} for card in additions)
        finished_reading = switches.answerer == "final" and not novelty
        start, end = min(c["start"] for c in outputs), max(c["end"] for c in [*outputs, *probe_calls])
        waves.append({"wave": wave, "readers": writes, "answerer": readout, "board": board.copy(),
                      "start": start, "engine_end": end,
                      "task_end": max(c["sequence_end"] for c in readouts) if stop else end})
        if switches != BASE_SWITCHES:
            waves[-1].update(answerer_calls=readouts, probe_calls=probe_calls,
                             answerer_distinct_outputs=distinct_readouts)
        if stop:
            break
    em, f1 = score_problem(answer, item)
    start = plan_call["start"] if plan_call else waves[0]["start"]
    return {"problem": item.id, "width": width, "waves": waves, "answer": answer, "em": em, "f1": f1,
            "parsable": answer is not None, "seconds": waves[-1]["task_end"] - start,
            "engine_seconds": waves[-1]["engine_end"] - start, "empty_slots": width - len(readers),
            **({"share_count": share_count, "plan": plan_call} if switches != BASE_SWITCHES else {})}


def run_item(engine, item, width, prompts, switches=BASE_SWITCHES, labels=None):
    episode = episode_waves(engine, item, width, prompts, switches, labels)
    try:
        queries = next(episode)
        while True:
            queries = episode.send(engine.generate(queries))
    except StopIteration as end:
        return end.value


def reference_request(base, label, item, plan, *, benchmark="musique"):
    task = item.policy_input()
    settings = plan["reference_settings"][base]
    prompt = body(task, all_evidence=True)
    instruction = final_instruction("T1" if benchmark == "browsecomp_plus" else task.task)
    if label == "default":
        return v2_request(task.id, f"{base}:{benchmark}:b16:0", "reference",
                          prompt + plan["prompts"]["reference_default_suffix"] + instruction,
                          settings["default_cap"])
    arm = "I0-think-long" if label == "long_thinking" else "I0"
    episode = Episode(task, 0, Settings(arm, seed=stable_seed(SEED, benchmark, "P-1")))
    return episode.request("sample:0", prompt + "\n" + instruction,
                           settings[f"{label}_cap"], thinking=label == "long_thinking")


def reference_result(label, item, call):
    output = compact(call)
    answer = parse(output["text"], item.task)
    em, f1 = score_problem(answer, item)
    return {"problem": item.id, "reference": label, "answer": answer, "em": em, "f1": f1,
            "parsable": answer is not None, "seconds": output["end"] - output["start"], "call": output}


def run(base):
    plan = read(PLAN)
    items = problems()
    assert [p.id for p in items] == plan["items"]
    folder = OUT / base
    engine = qualified_engine(base, prefix_cache=True, max_context=40960, text_stops=True,
                              record_token_timing=True)
    try:
        write_json(folder / "engine.json", {"stack": engine.stack, "load_seconds": engine.load_seconds,
                                            "plan": source(PLAN)})
        for width in CELLS[base]:
            assert engine.reset_cache()
            dest = folder / f"b{width}"
            for item in items:
                path = dest / f"{item.id.replace(':', '_')}.json"
                if not path.is_file():
                    write_json(path, run_item(engine, item, width, plan["prompts"]))
            print(f"{base} I7 B={width}: {len(items)} tasks", flush=True)
        for label in REFERENCES:
            assert engine.reset_cache()
            dest = folder / label
            requests = [reference_request(base, label, item, plan) for item in items]
            timing_n = 20 if label == "long_thinking" else len(items)
            for item, request in zip(items[:timing_n], requests[:timing_n], strict=True):
                path = dest / f"{item.id.replace(':', '_')}.json"
                if not path.is_file():
                    call, = engine.generate([request])
                    write_json(path, reference_result(label, item, call))
            pending = [
                (item, request, path) for item, request in zip(items[timing_n:], requests[timing_n:], strict=True)
                if not (path := dest / f"{item.id.replace(':', '_')}.json").is_file()
            ]
            for (item, _, path), call in zip(pending, engine.generate([entry[1] for entry in pending]), strict=True):
                row = reference_result(label, item, call)
                row["seconds"] = None
                write_json(path, row)
            print(f"{base} reference {label}: {len(items)} tasks, {timing_n} timed individually", flush=True)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", *CELLS))
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run(args.action)


if __name__ == "__main__":
    guarded(main)
