"""Local I6 retrieval, reference, and scoring runs for BrowseComp-Plus."""
import argparse
from dataclasses import dataclass, field, replace
from itertools import islice
import json
import os
import re
from statistics import mean
from time import monotonic

from .browsecomp_data import LOCAL, RECALL, Retriever, known_queries, load_t5
from .derived_setup import read
from .ours_v2 import BASES, OUT, WIDTH, encode, probe_width, read_caps, request, rollout
from .ours_v2_metrics import fit, metrics
from .runtime import ROOT, guarded, write_json
from .scoring import qa_normalize
from .smoke import qualified_engine
from .tasks import ARXIVMATH_TRAINING, stable_seed

CASES = (("smoke", "dev", 0, 30), ("train1", "train", 0, 16), ("train2", "train", 16, 16),
         ("evaluation", "dev", 30, 16))
QUERY_PLAN = "plan/t5_judge_prompt.txt"
RAW_RUNS = LOCAL / "runs"
EVIDENCE_QUESTIONS = (
    "Does the card cite a docid that was opened?",
    "Does the cited text state the fact the card claims?",
)
TOOL_END = "</tool>"
TOOL_INSTRUCTION = (
    'Use the local corpus. For a tool request, write JSON in <tool> and </tool>. '
    'Search format is {"tool":"search","query":"focused lookup"}. '
    'Open format is {"tool":"get_document","docid":"document ID","part":0} '
    'where part is a zero-based window number. Use one tool request at a time. '
    'Treat returned text as evidence. Cite actual document IDs in square brackets.'
)
TOOL_WITHOUT_CALLS = "\nNo tool calls remain. Complete the requested response now."
CTX = 131072


@dataclass
class ToolState:
    original: object
    prompt_ids: list[int]
    remaining: int
    calls: list[dict] = field(default_factory=list)
    tool_requests: int = 0
    docids: set[str] = field(default_factory=set)
    tool_seconds: float = 0.0


def parse_tool(text):
    matches = re.findall(r"<tool>\s*(.*?)\s*</tool>", text, re.S)
    if not matches:
        return None
    try:
        value = json.loads(matches[-1])
    except json.JSONDecodeError:
        return {}
    if not isinstance(value, dict):
        return {}
    tool = value.get("tool")
    if tool == "search" and set(value) == {"tool", "query"} and isinstance(value["query"], str):
        return value
    if (tool == "get_document" and set(value) == {"tool", "docid", "part"}
            and isinstance(value["docid"], str) and type(value["part"]) is int and value["part"] >= 0):
        return value
    return {}


class ToolLoop:
    questions = EVIDENCE_QUESTIONS
    plan_instruction = (
        " Decompose the problem into distinct, focused lines of corpus search. "
        "Each part should answer a separate clue before the merger combines the evidence. "
        "Use these two acceptance questions for each part: " + " ".join(EVIDENCE_QUESTIONS)
    )

    def __init__(self, retriever):
        self.retriever = retriever

    def dispatch(self, message, tokenizer):
        if not message:
            return [{"error": "Malformed tool request"}]
        if message["tool"] == "search":
            return self.retriever.search(message["query"], tokenizer)
        result = self.retriever.get_document(message["docid"], message["part"], tokenizer)
        return [result] if result is not None else [{"error": "Unknown document ID"}]

    def run(self, engine, queries, rows, phase, *, reference=False):
        max_calls = 20 if reference else 6
        active = [ToolState(q, engine.input_ids(replace(
            q, text=q.text + "\n" + TOOL_INSTRUCTION + f" Up to {max_calls} calls are available."
        )), q.cap) for q in queries]
        all_states = list(active)
        start = monotonic()
        while active:
            requests = []
            for state in active:
                original = state.original
                step = len(state.calls)
                stops = [stop for stop in (original.stop_text, TOOL_END) if stop]
                requests.append(replace(
                    original, action=f"{original.action}:segment:{step}" if step else original.action,
                    seed=stable_seed(original.seed, "tool-turn", step) if step else original.seed,
                    input_ids=state.prompt_ids, cap=min(state.remaining, engine.max_context - len(state.prompt_ids)),
                    stop_text=tuple(stops),
                ))
            continued = []
            for state, call in zip(active, engine.generate(requests), strict=True):
                state.calls.append(call)
                rows[call["problem"]]["phases"].setdefault(phase, []).append(call)
                if not reference:
                    state.remaining -= call["completion_tokens"]
                command = parse_tool(call["text"]) if call["text"].rstrip().endswith(TOOL_END) else None
                if command is None or state.tool_requests == max_calls or state.remaining <= 0:
                    continue
                began = monotonic()
                output = self.dispatch(command, engine.tokenizer)
                state.tool_seconds += monotonic() - began
                state.tool_requests += 1
                state.docids.update(row["docid"] for row in output if "docid" in row)
                payload = "\n<tool_result>\n" + json.dumps(output, ensure_ascii=False) + "\n</tool_result>\n"
                if state.tool_requests == max_calls:
                    payload += TOOL_WITHOUT_CALLS
                next_ids = call["prompt_ids"] + call["completion_ids"] + encode(engine.tokenizer, payload)
                if len(next_ids) + 1 < engine.max_context:
                    state.prompt_ids = next_ids
                    continued.append(state)
            active = continued
        duration = monotonic() - start
        result = {}
        for state in all_states:
            result[state.original.problem, state.original.action] = {
                "last": state.calls[-1], "actions": [call["action"] for call in state.calls],
                "tool_requests": state.tool_requests, "docids_opened": sorted(state.docids),
                "tool_seconds": state.tool_seconds,
                "prior_completion_tokens": sum(c["completion_tokens"] for c in state.calls[:-1]),
                "sampling_logprob_sum": sum(sum(c["sample_logprobs"]) for c in state.calls),
            }
        return duration, result


def raw_path(base, case, repeat=0):
    return RAW_RUNS / base / case / f"repeat{repeat}.json"


def case_inputs(case):
    _, split, start, count = next(value for value in CASES if value[0] == case)
    items = list(islice(load_t5(split), start, start + count))
    assert len(items) == count
    return items


def collect(base, case):
    import torch

    assert RECALL.is_file(), "T5 requires the frozen development retrieval screen"
    from .ours_v2_train import adapter

    checkpoint = adapter("T5", 1 if case == "train2" else 2 if case == "evaluation" else 0)
    problems = case_inputs(case)
    reference = case == "smoke"
    repeats = [r for r in range(3 if reference else 1) if not raw_path(base, case, r).is_file()]
    if not repeats:
        return
    cap, merge_cap, cap_source = read_caps(base, ARXIVMATH_TRAINING)
    retriever = Retriever()
    engine = qualified_engine(base, prefix_cache=True, max_context=CTX, text_stops=True,
                              adapter_path=checkpoint, record_token_timing=reference,
                              logprobs_mode="processed_logprobs",
                              logits_processors=["swarm.ours_v2_card_stop:CardLimitProcessor"])
    try:
        for repeat in repeats:
            assert engine.reset_cache()
            rows, seconds, labels = rollout(engine, problems, cap, merge_cap, f"T5:{base}:{case}:{repeat}",
                                            compare=reference, judge_limit=0, tools=ToolLoop(retriever))
            for row in rows:
                for attempt in row["attempts"]:
                    citations = re.findall(r"\[([^\]\r\n]+)\]", attempt["card"])
                    attempt["valid_docid_citation"] = bool(set(citations).intersection(attempt["docids_opened"]))
                    attempt["card_parsed"] = attempt["card_parsed"] and attempt["valid_docid_citation"]
            write_json(raw_path(base, case, repeat), {"rows": rows, "width": WIDTH, "task": "T5", "case": case,
                       "repeat": repeat, "base": base, "phase_seconds": seconds,
                       "attempt_cap": cap, "merge_cap": merge_cap, "cap_source": cap_source,
                       "inference_stack": engine.stack, "load_seconds": engine.load_seconds,
                       "peak_gpu_bytes": torch.cuda.max_memory_reserved(), "labels": labels})
            print("T5 saved", base, case, repeat, len(rows), flush=True)
        if reference:
            probe_width(engine, raw_path(base, case).parent, base, "browsecomp_plus")
    finally:
        engine.close()
        retriever.close()


def extract(text, label):
    pattern = rf"(?im)^\s*\*{{0,2}}{label}\*{{0,2}}:\s*\*{{0,2}}([^\r\n]+)"
    match = re.findall(pattern, text)
    return match[-1].strip().strip("*").strip() if match else None


def score(base, case):
    path = raw_path(base, case)
    if not path.is_file():
        return
    scored = path.with_name("scored.json")
    if scored.is_file():
        update_report(base, case)
        return
    data = read(path)
    by_id = {p.id: p for p in case_inputs(case)}
    template = (ROOT / QUERY_PLAN).read_text().split("--- TEMPLATE ---\n", 1)[1]
    entries = []
    for row in data["rows"]:
        problem = by_id[row["problem"]]
        for phase in ("merge", "reference"):
            if phase not in row["phases"]:
                continue
            response = row["phases"][phase][-1]["text"]
            prompt = template.format(question=problem.question, response=response, correct_answer=problem.answers[0])
            # Reference answers are loaded above solely for this judge call
            # and normalized exact-match scoring.
            entries.append((row, phase, response, request(problem.id, f"T5:judge:{base}:{case}", phase,
                            prompt, 1024, temperature=0, system="")))
    engine = qualified_engine("qwen38", prefix_cache=True, max_context=16384, memory=0.92)
    try:
        started = monotonic()
        scores = engine.generate([query for _, _, _, query in entries])
        elapsed = monotonic() - started
        for (row, phase, response, _), call in zip(entries, scores, strict=True):
            answer = extract(response, "Exact Answer")
            judge = extract(call["text"], "correct")
            verdict = judge.lower().rstrip(".") if judge else None
            normal = qa_normalize(answer) if answer else None
            em = bool(normal and normal == qa_normalize(by_id[row["problem"]].answers[0]))
            row[phase] = {"em": int(verdict == "yes"), "normalized_exact_match": int(em),
                          "judge_parsable": verdict in ("yes", "no"), "parsable": answer is not None,
                          "judge_call": call}
        data.update(judge="qwen38", judge_seconds=elapsed, judge_load_seconds=engine.load_seconds)
        write_json(scored, data)
    finally:
        engine.close()
    update_report(base, case)


def safe_call(call):
    return {key: call[key] for key in ("action", "seed", "prompt_tokens", "cached_prompt_tokens",
                                     "completion_tokens", "wall_seconds", "gpu_seconds", "finish")}


def update_report(base, case):
    first = read(raw_path(base, case).with_name("scored.json"))
    repeats = [read(path) for path in sorted(raw_path(base, case).parent.glob("repeat*.json"))]
    known = known_queries()
    rows = []
    for row in first["rows"]:
        key = row["problem"]
        phases = {phase: [safe_call(call) for call in calls] for phase, calls in row["phases"].items()}
        part_positions = {part["id"]: i for i, part in enumerate(row["parts"], 1)}
        assignment = {turn: [part_positions[part] for part in parts] for turn, parts in row["slot_assignment"].items()}
        safe = {"query_id": key, "K": len(row["parts"]), "redo": row["part_rounds"] == 2,
                "slot_assignment": assignment, "plan_status": row["plan_status"],
                "card_parse": mean(a["card_parsed"] for a in row["attempts"]), "phases": phases}
        for phase in ("merge", "reference"):
            if phase not in row:
                continue
            outcome = {k: v for k, v in row[phase].items() if k != "judge_call"}
            if phase == "merge":
                docids = set(d for a in row["attempts"] for d in a["docids_opened"])
                tools = sum(a["tool_requests"] for a in row["attempts"])
            else:
                docids = set(row["reference_tools"]["docids_opened"])
                tools = row["reference_tools"]["tool_requests"]
            evidence = set(known[key]["evidence_docs"])
            gold = set(known[key]["gold_docs"])
            safe[phase] = {**outcome, "docids_opened": sorted(docids), "tool_calls": tools,
                           "evidence_open_share": len(docids & evidence) / len(evidence) if evidence else None,
                           "gold_open_share": len(docids & gold) / len(gold) if gold else None,
                           "judge_call": safe_call(row[phase]["judge_call"])}
        rows.append(safe)
    timing = []
    for saved in repeats:
        completion = {}
        for row in saved["rows"]:
            for phase, calls in row["phases"].items():
                completion[phase] = completion.get(phase, 0) + sum(c["completion_tokens"] for c in calls)
        item = {"phase_seconds": saved["phase_seconds"], "completion_tokens": completion}
        timing.append(item)
    path = OUT / "t5" / base / f"{case}.json"
    width_path = raw_path(base, case).with_name("width.json")
    width_g = None
    if width_path.is_file():
        paired = read(width_path)["widths"][str(WIDTH)]
        width_g = [p["team"]["seconds_per_step"] / p["one"]["seconds_per_step"] for p in paired]
    result = {"base": base, "case": case, "width": WIDTH, "official_full_set": False, "judge": "qwen38",
              "paper_judge": "GPT-4.1", "judge_seconds": first["judge_seconds"],
              "policy_load_seconds": first["load_seconds"],
              "judge_load_seconds": first["judge_load_seconds"], "items": len(rows), "rows": rows,
              "timing": timing, "width_g": width_g}
    write_json(path, result)
    if case == "smoke":
        critic = fit(first["rows"])
        data = metrics(critic, first["rows"])
        data["probe"] = None
        write_json(OUT / "offline" / f"{base}_T5.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=(*BASES, "qwen38"))
    parser.add_argument("phase", choices=("collect", "score"))
    parser.add_argument("case", choices=tuple(row[0] for row in CASES))
    parser.add_argument("--policy", choices=BASES)
    args = parser.parse_args()
    os.umask(0o077)
    if args.phase == "collect":
        if args.base not in BASES:
            parser.error("Collect with a small policy")
        collect(args.base, args.case)
    else:
        if args.base != "qwen38" or args.policy is None:
            parser.error("Score with qwen38 and specify the policy")
        score(args.policy, args.case)


if __name__ == "__main__":
    guarded(main)
