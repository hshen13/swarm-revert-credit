"""Offline audit for clean_train. Run from the clean experiment root.

No training code or serialized optimizer is executed. Plain files take priority
over .gz siblings. All recorded SHA-256s refer to decompressed contents.
Exit 0 verified, 1 invalid, 2 incomplete, 3 first-update differences to review.
Use --tokenizer /path/to/pinned/snapshot for exact prompt token replay with
the locally installed transformers library. Otherwise only stdlib is needed.
"""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import re
import string
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, pstdev, pvariance

BASE = "qwen35_9b"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
ARMS = ("F-RP",)
SEED = 20261126
TRAIN_ORDER = "921212c8d059671acf78cfa71b2c8830dff61dee8194d8eef2b3bafcef22c6a2"
TOKENS = ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")
VALUE = re.compile(r"VALUE:[ \t]*([^|\r\n]+)")
TRAIN = Path("results/clean_train")
ADAPTER = Path("adapters/clean_train")
PLAN = Path("plan/clean")
SOURCE = Path("code/swarm")


def check(test, reason):
    if not test:
        raise ValueError(reason)


def same(actual, expected, reason):
    if isinstance(expected, float):
        check(math.isfinite(actual) and math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10), reason)
    elif isinstance(expected, dict):
        check(actual.keys() == expected.keys(), reason)
        for k, v in expected.items():
            same(actual[k], v, reason)
    elif isinstance(expected, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            same(a, b, reason)
    else:
        check(actual == expected, reason)


def fields(actual, **expected):
    for k, value in expected.items():
        same(actual[k], value, f"unexpected {k}")


def present(path):
    return path.is_file() or Path(str(path) + ".gz").is_file()


def stream(path):
    return path.open("rb") if path.is_file() else gzip.open(str(path) + ".gz", "rb")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with stream(path) as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path, expected=None):
    with stream(path) as f:
        data = f.read()
    if expected is not None:
        check(sha(data) == expected, f"SHA-256 mismatch at {path}")
    return json.loads(data)


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode())


def stable(*parts):
    b = json.dumps(parts, separators=(",", ":"), ensure_ascii=False).encode()
    return int.from_bytes(hashlib.blake2s(b, digest_size=8).digest(), "big") >> 1


def sources():
    audit = read(PLAN / "split_audit.json")
    hashes = audit["files_sha256"]
    split = read(PLAN / "split.json", hashes["split.json"])
    keys = split["train"]
    check([len(split[k]) for k in ("train", "dev", "held")] == [128, 50, 300] and
          len(set(keys + split["dev"] + split["held"])) == 478, "split overlap or missing ID")
    check(sha("\n".join(keys).encode()) == TRAIN_ORDER, "wrong training order")
    for values in audit["checks"].values():
        check(not any(v for k, v in values.items() if k != "bodies_jaccard85"), "split leakage")
    inputs, labels = PLAN / "train.inputs.jsonl", PLAN / "train.labels.jsonl"
    for p in (inputs, labels):
        check(file_sha(p) == hashes[p.name], f"split hash mismatch at {p}")
    tasks = {}
    with stream(inputs) as inp, stream(labels) as lab:
        for key, x, y in zip(keys, inp, lab, strict=True):
            q, g = json.loads(x), json.loads(y)
            check(set(q) == {"id", "question", "evidence"} and q["id"] == g["id"] == key and
                  g["answers"] and len(set(g["answers"])) == len(g["answers"]), "task or label mismatch")
            tasks[key] = (q, g["answers"])
    files = ("plan/train_v4pp.json", "plan/smoke_v4pp.json", "plan/models.json", "plan/a27_models.json",
             "results/adapter_a42/qwen35_9b/summary.json", "data/raw/musique_train.jsonl")
    inputs_sha = {name: file_sha(Path(name)) for name in files}
    check(inputs_sha[files[-1]] == audit["raw_sha256"]["train"], "unexpected raw MuSiQue")
    check(read(Path(files[-2]))["passed"], "adapter gate")
    check(read(Path(files[0]))["learning_rate"] == 2e-5, "learning rate")
    code = {p.name: file_sha(p) for p in SOURCE.glob("*.py")
            if not p.name.startswith("clean_") or p.name == "clean_train.py"}
    check("clean_train.py" in code and "ours_a24.py" in code, "missing trainer code")
    fixed = dict(schema=2, base=BASE, base_revision=REV, base_seed=SEED, split_sha256=hashes["split.json"],
                 deterministic_optimization=True, python_hash_seed=0, cublas_workspace=":4096:8",
                 ordered_train_digest=digest(keys), initial_board=[], allocation="one shuffle, no support labels",
                 updates=8, optimizer_steps_per_update=8, questions_per_update=16, rollouts_per_question=4,
                 width=16, temperature=0.7, lr=2e-5, padding="right", reader_cap=32, answerer_cap=16,
                 inputs=inputs_sha, code=code)
    return tasks, fixed


@lru_cache(maxsize=40000)
def norm(text):
    out = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", out).split())


def parse(text):
    text = text.strip()
    if re.fullmatch(r"ANSWER:[ \t]*\S[^\r\n]*", text, flags=re.I):
        text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text.rsplit("</think>", 1)[-1])
        m = re.fullmatch(r"[ \t]*(?:\*\*)?(?:final )?answer[ \t]*:(?:\*\*)?[ \t]*(.+)", text, re.I)
        if m:
            return m.group(1).strip().strip("*").strip() or None
    return None


def score(prediction, gold):
    if prediction is None:
        return 0., 0.
    p, refs = norm(prediction), set(map(norm, gold))

    def f1(r):
        if not r or not p or {r, p} & {"yes", "no", "no answer"}:
            return float(r == p)
        return 2 * (Counter(p.split()) & Counter(r.split())).total() / (len(p.split()) + len(r.split()))

    return float(p in refs), max(map(f1, refs))


def hands_for(q):
    indices = list(range(len(q["evidence"])))
    random.Random(stable(SEED, q["id"], 16, "evidence")).shuffle(indices)
    return [indices[i::16] for i in range(16)]


def hits(value, text):
    return bool(norm(value)) and norm(value) in norm(text)


def triggers(board, wave, slot, hand, docs):
    return list(dict.fromkeys(c["value"] for c in board if c["wave"] == wave - 1 and c["reader"] != slot
                              and any(hits(c["value"], docs[p]) for p in hand)))


def card(text, reader, hand, docs, board, new):
    text = text.strip()
    if text == "NONE":
        return "none", None
    match = VALUE.fullmatch(text)
    if not match or not match[1].strip():
        return "format", None
    value = match[1].strip()
    duplicate = any(norm(c["value"]) == norm(value) for c in board)
    result = {"value": value, "reader": reader}
    for i in hand:
        title, _, body = docs[i].partition("\n")
        for line in re.split(r"(?<=[.!?])\s+", body.strip()):
            if hits(value, line):
                result.update(key=title, sentence=line, paragraph=i)
                if duplicate:
                    return "duplicate_value", result
                if norm(title) == norm(value):
                    return "value_equals_key", result
                if any(norm(c["key"]) == norm(title) and norm(c["value"]) == norm(value) for c in new):
                    return "duplicate_pair", result
                return "posted", result
    return ("duplicate_value" if duplicate else "sentence_not_located"), result


def policy_text(q, board, share=None, values=(), final=False):
    text = "Problem:\n" + q["question"] + "\n\n\nBoard:"
    for c in board:
        text += f'\n\n- {c["key"]} → {c["value"]}: "{c["sentence"]}"'
    if share is None:
        return text + "\n\nUse the board to answer the question. Write only ANSWER: <shortest answer span>" + (
            "." if final else " if the board has enough information, or MORE if you need more information.")
    message = ("Your evidence mentions the board value(s): " + "; ".join(values) +
               ". Report the fact your evidence gives about them that is needed to answer the question. "
               "Do not repeat a board value." if values else
               "Report one fact from your share that is needed to answer the question given the board.")
    return (text + "\n\nYour evidence:\n" + share + "\n\n" + message +
            " VALUE is the new entity as it appears in the evidence. Write only one line: VALUE: <span>\n"
            "If you have nothing new to add, write only NONE.")


class PromptCheck:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.checked = 0

    @lru_cache(maxsize=8192)
    def encode(self, text):
        messages = [{"role": "system", "content": "Solve the task by following the instructions for your assigned role."},
                    {"role": "user", "content": text}]
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=False, enable_thinking=False)

    def verify(self, call, *args, **kwargs):
        if self.tokenizer:
            check(call["prompt_ids"] == self.encode(policy_text(*args, **kwargs)),
                  "factual prompt not reproduced from permitted fields")
            self.checked += 1

    def aliases(self, answers):
        groups = {}
        for answer in answers:
            key = tuple(self.tokenizer.encode("ANSWER: " + answer, add_special_tokens=False)) if self.tokenizer else answer
            groups.setdefault(key, []).append(answer)
        return list(groups.values())


def factual_calls(row):
    calls = {}
    for i, w in enumerate(row["waves"], 1):
        for entry in w["readers"]:
            c = entry["call"]
            fields(c, action=f"wave:{i}:reader:{entry['reader']}")
            check(c["action"] not in calls, "duplicate reader call")
            calls[c["action"]] = c
        if w["answerer"] is not None:
            c, = w["answerer_samples"]
            fields(c, action=f"wave:{i}:answerer")
            fields(c, **w["answerer"])
            check(c["text"] == w["answerer"]["text"], "answerer mismatch")
            calls[c["action"]] = c
        else:
            check(not w.get("answerer_samples"), "unrecorded answer")
    return calls


def route(calls, q, gold, episode, offset, hands, *, row=None, prompts=None, excluded=None):
    """Independently rebuild routing, accepted cards and outcome, also for ablated replicas."""
    docs = q["evidence"]
    board, unused = [], dict(calls)

    def take(role):
        action = f"wave:{wave}:{role}"
        c = unused.pop(action)
        fields(c, action=action, seed=stable(SEED, episode, action) + offset, thinking=False,
               temperature=0.7, cap=16 if role == "answerer" else 32)
        check(0 < c["completion_tokens"] <= c["cap"] and 0 <= c["cached_prompt_tokens"] <= c["prompt_tokens"],
              "invalid call length")
        if row is not None:
            check(c["completion_tokens"] == len(c["completion_ids"]) == len(c["sample_logprobs"]) and
                  len(c["prompt_ids"]) == c["prompt_tokens"] and all(map(math.isfinite, c["sample_logprobs"])),
                  "bad replay tokens")
        return c

    for wave in range(1, 6):
        links = {r: triggers(board, wave, r, hand, docs) for r, hand in enumerate(hands)}
        slots = [r for r in range(16) if r != excluded and (wave == 1 or links[r])]
        final = wave == 5 or not slots
        ask = final or wave >= 3
        if row is not None:
            w = row["waves"][wave - 1]
            fields(w, wave=wave, board_before=board, final_answerer=final)
            check((w["answerer"] is not None) == ask, "answerer timing mismatch")
        stop = final
        if ask:
            answerer = take("answerer")
            if prompts:
                prompts.verify(answerer, q, board, final=final)
            stop = stop or answerer["text"].strip() != "MORE"
        additions = []
        if row is not None:
            check([e["reader"] for e in w["readers"]] == ([] if stop else slots), "reader route mismatch")
        if not stop:
            for j, r in enumerate(slots):
                c = take(f"reader:{r}")
                status, report = card(c["text"], r, hands[r], docs, board, additions)
                if row is not None:
                    share = "\n\n".join(docs[p] for p in hands[r])
                    fields(w["readers"][j], share=r, share_chars=len(share), triggers=links[r],
                           check=status, card=report, posted=status == "posted", used=True)
                    prompts.verify(c, q, board, share, links[r])
                if status == "posted":
                    additions.append(dict(report, wave=wave, share=r))
        board.extend(additions)
        if row is not None:
            fields(w, board=board)
        if stop:
            check(not unused, "unused calls")
            answer = parse(answerer["text"])
            em, f1 = score(answer, gold)
            if row is not None:
                fields(row, answer=answer, em=em, f1=f1, parsable=answer is not None)
                check(len(row["waves"]) == wave, "unexpected trailing waves")
            return em
    raise ValueError("no answerer")


def add_expected(expected, row, c, value):
    key = row["episode"], c["action"]
    check(key not in expected, "duplicate advantage")
    expected[key] = value


def readouts(row):
    return (w for wave in row["waves"] for w in wave["readers"])


def answers(row):
    return [c for wave in row["waves"] for c in wave.get("answerer_samples", ())]


def edit(board, writes, index, cascade):
    gone, shared = {index}, []
    if cascade:
        for j in range(index + 1, len(board)):
            c = board[j]
            links = writes[c["wave"], c["reader"]]
            parents = {i for i, b in enumerate(board[:j]) if b["wave"] + 1 == c["wave"] and
                       b["reader"] != c["reader"] and b["value"] in links}
            if parents & gone:
                if parents - gone:
                    shared.append(j)
                else:
                    gone.add(j)
    return [c for i, c in enumerate(board) if i not in gone], shared



def verify_repair(row, q, root, survivors, counts):
    identity = lambda c: (c["wave"], c["reader"])
    target = identity(root)
    hands = hands_for(q)
    slots = {identity(c): c for c in survivors}
    removed = [j for j,c in enumerate(row["waves"][-1]["board"]) if identity(c) not in slots]
    counts["edits"] += 1
    counts["cascades"] += int(len(removed) > 1)
    trial, tests, additions = [], [], []
    for wave, layer in enumerate(row["waves"], 1):
        earlier = len(trial)
        for w in layer["readers"]:
            r = w["reader"]
            if (wave, r) in slots:
                trial.append(slots[wave, r])
                continue
            if (wave, r) <= target or w["check"] not in ("duplicate_pair","duplicate_reader_value","duplicate_value"):
                continue
            counts["candidates"] += 1
            original = set(w["triggers"])
            available = {c["value"] for c in trial[:earlier] if c["reader"] != r and c["wave"]+1 == wave}
            if wave > 1 and not original.intersection(available):
                tests.append([wave,r,"trigger_lost"])
                counts["lost_trigger"] += 1
                continue
            status, value = card(w["call"]["text"], r, hands[r], q["evidence"], trial[:earlier], trial[earlier:])
            tests.append([wave,r,status])
            if status == "posted":
                trial.append(dict(value, share=r, wave=wave))
                additions.append([wave,r])
    counts["repaired_edits"] += int(bool(additions))
    counts["insertions"] += len(additions)
    return trial, dict(removed=removed, checked=tests, inserted=additions,
                       erased_sha256=digest(survivors), repaired_sha256=digest(trial))


def verify_scoring_stream(data):
    logps, paths = data["log_scores"], data["score_paths"]
    check(len(paths) == len(logps) and len(set(paths)) == 1, "alias scoring paths")
    if paths[0] == "eager_vllm":
        same([[c["prompt_suffix_log_likelihood"] for c in g] for g in data["eager_vllm_calls"]],
             logps, "changed alias likelihood")
    else:
        check(paths[0] == "training_forward" and data["crosscheck"]["passed"] and
              data["crosscheck"]["boards"] == 20 and data["crosscheck"]["max_abs_board_logp"] <= 1e-3,
              "unqualified alias fallback")
    fields(data["scorer_stack"], model_revision=REV, tokenizer_revision=REV, enable_prefix_caching=False,
           async_scheduling=False, batch_invariant=False, shrink_split_k=1, submission="pause_enqueue_resume",
           shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
           batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876")
    if paths[0] == "eager_vllm":
        for field in TOKENS:
            check(data[field] == sum(call[field] for b in data["eager_vllm_calls"] for call in b),
                  "scorer token accounting mismatch")
    check(math.isfinite(data["gpu_seconds"]) and data["gpu_seconds"] >= 0, "invalid scorer duration")
    return logps, paths


def board_credit(arm, rows, tasks, scores, summary, prompts):
    data = scores["scoring"]
    logps, paths = verify_scoring_stream(data)
    secondary = scores["repair_scoring"]
    elapsed = data["gpu_seconds"]
    if secondary is not None:
        extra_logps, extra_paths = verify_scoring_stream(secondary)
        check(extra_paths[0] == paths[0] and secondary["scorer_stack"] == data["scorer_stack"],
              "mixed scorer paths or stacks")
        elapsed += secondary["gpu_seconds"]
    else:
        extra_logps = []
    fields(summary["credit"], gpu_seconds=elapsed, reader_score="s_sync", answerer_score="s_sync",
           scores={"path": str(TRAIN / f"{arm}-s{summary['seed_index']}" / f"update_{summary['step']}" /
                               "scores.json").replace("\\", "/"), "sha256": summary["files"]["scores.json"]})
    fields(summary["credit"]["advantages"], sha256=summary["files"]["advantages.json"])
    index = 0

    def probability(board):
        nonlocal index
        vals = logps[index]
        check(len(groups) == len(vals), "alias tokenization ambiguity, retry with --tokenizer")
        check(all(math.isfinite(v) and v <= 1e-6 for v in vals), "invalid log probability")
        if prompts.tokenizer and paths[0] == "eager_vllm":
            n = len(prompts.encode(policy_text(q, board, final=True)))
            for group, call in zip(groups, data["eager_vllm_calls"][index], strict=True):
                suffix = prompts.tokenizer.encode("ANSWER: " + group[0], add_special_tokens=False)
                fields(call, prompt_tokens=n + len(suffix))
        index += 1
        present_values = {norm(c["value"]) for c in board}
        ps = list(map(math.exp, vals))
        return [sum(ps), sum(p for group, p in zip(groups, ps, strict=True)
                             if any(norm(a) in present_values for a in group))]

    expected, factual, removals = {}, {}, {}
    check(arm == "F-RP", "wrong repair arm")
    counts = dict(edits=0, cascades=0, candidates=0, lost_trigger=0, repaired_edits=0, insertions=0,
                  diagnostic_boards=0, changed_scores=0, changed_gt_1em6=0, changed_gt_1em3=0)
    substitutions = []
    edits = iter(scores["edits"])
    for row in rows:
        ep, board = row["episode"], row["waves"][-1]["board"]
        q, gold = tasks[row["problem"]]
        groups = prompts.aliases(gold)
        factual[ep] = probability(board)
        if arm != "F-GS":
            writes = {(wave["wave"], w["reader"]): w["triggers"] for wave in row["waves"] for w in wave["readers"]}
            for i, report in enumerate(board):
                survivors, shared = edit(board, writes, i, True)
                values = probability(survivors)
                repaired, trace = verify_repair(row, q, report, survivors, counts)
                record = next(edits)
                key = ep, report["wave"], report["reader"]
                fields(record, episode=ep, wave=report["wave"], reader=report["reader"],
                       shared_children=shared, repair=trace)
                if trace["inserted"]:
                    fields(record, baseline_scores=values)
                    substitutions.append((key, q, groups, repaired, values, record))
                else:
                    fields(record, baseline_scores=None, scores=values, delta_sync=0.)
                    removals[key] = values[1]
    same(scores["factual"], factual, "factual alias aggregation")
    check(index == len(logps) and next(edits, None) is None, "unexpected S score query")
    total = index + len(extra_logps)
    check(len(substitutions) == len(extra_logps) and bool(substitutions) == (secondary is not None),
          "repair stream coverage mismatch")
    # Rebind the likelihood source only after the entire S inventory was replayed.
    data, logps, index = secondary, extra_logps, 0
    for key, q, groups, repaired, baseline, record in substitutions:
        values = probability(repaired)
        fields(record, scores=values, delta_sync=values[1]-baseline[1])
        removals[key] = values[1]
        diff = abs(values[1] - baseline[1])
        counts["diagnostic_boards"] += 1
        counts["changed_scores"] += int(diff != 0)
        counts["changed_gt_1em6"] += int(diff > 1e-6)
        counts["changed_gt_1em3"] += int(diff > 1e-3)
    check(index == len(extra_logps), "unconsumed repair queries")
    for row in rows:
        ep = row["episode"]
        level = factual[ep][1]
        if arm == "F-GS":
            peers = [factual[r["episode"]][1] for r in rows if r["problem"] == row["problem"] and r != row]
            group = level - math.fsum(peers) / 3
        for wave in row["waves"]:
            for w in wave["readers"]:
                if arm == "F-GS":
                    delta = group
                elif w["posted"]:
                    delta = level - removals[ep, wave["wave"], w["reader"]]
                else:
                    delta = 0.
                add_expected(expected, row, w["call"], delta)
        outcome = float(row["em"] and norm(row["answer"]) in
                        {norm(c["value"]) for c in row["waves"][-1]["board"]})
        actions = answers(row)
        for i, c in enumerate(actions):
            add_expected(expected, row, c, outcome - level if i == len(actions) - 1 else 0.)
    check(scores["repair_counts"] == summary["credit"]["repair_counts"] == counts,
          "substitution count mismatch")
    return expected, {"boards": total, "edits": len(removals), "path": paths[0], "repair_counts": counts}


def normalize(values):
    center, scale = mean(values), pstdev(values) + 1e-6
    return [(x - center) / scale for x in values]


def judge(text, names):
    text = text.strip()
    if text.startswith("\x60\x60\x60") and text.endswith("\x60\x60\x60"):
        text = text.partition("\n")[2][:-3].strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {}, False
    if not isinstance(obj, list):
        return {}, False
    grades = {}
    for part in obj:
        if not isinstance(part, dict):
            return {}, False
        key, label, conf = (part.get(k) for k in ("id", "label", "confidence"))
        if (key not in names or key in grades or label not in ("helpful", "neutral", "harmful")
                or type(conf) not in (int, float) or not 0 <= conf <= 1):
            return {}, False
        grades[key] = {"helpful": 1, "neutral": 0, "harmful": -1}[label] if conf >= 0.8 else 0
    return (grades, True) if set(grades) == set(names) else ({}, False)


def lead_credit(rows, judged, summary):
    expected, grades = {}, defaultdict(dict)
    replies = iter(judged["calls"])
    passed = 0
    for row in rows:
        ep = row["episode"]
        for w in row["waves"]:
            reports = [r["call"] for r in w["readers"] if r["call"]["finish"] == "stop" and
                       r["call"]["completion_ids"] and r["call"]["text"].strip()]
            for i in range(0, len(reports), 2):
                ids = [c["action"] for c in reports[i:i+2]]
                reply = next(replies)
                scores, ok = judge(reply["text"], ids)
                fields(reply, episode=ep, action=f"lead:wave:{w['wave']}:{i}", report_ids=ids,
                       cap=256, seed=stable(reports[i]["seed"], "LEAD"), temperature=0., parsable=ok)
                grades[ep].update(scores)
                passed += ok
    check(next(replies, None) is None and grades == judged["labels"], "bad judge aggregation")
    fields(summary["credit"], judge_calls=len(judged["calls"]), parsable_judges=passed)
    anneal = 0.4 - 0.2 * min(1., max(0., ((summary["step"] - 1) / 7 - 0.1) / 0.6))
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        for row, value in zip(group, normalize([r["em"] for r in group]), strict=True):
            readers = [w["call"] for w in readouts(row)]
            gate = [value if value * grades[row["episode"]].get(c["action"], 0) >= 0 else 0. for c in readers]
            active = max(1, sum(v != 0 for v in gate))
            for c, g in zip(readers, gate, strict=True):
                add_expected(expected, row, c, g * anneal / active / c["completion_tokens"])
            total = sum(c["completion_tokens"] for c in answers(row))
            for c in answers(row):
                add_expected(expected, row, c, value / total)
    return expected, {"judge_calls": len(judged["calls"]), "parsable_judges": passed}


def ablations(rows, tasks, get, ccpo, offset, summary):
    results = {}
    totals = Counter()
    for i in range(0, len(rows), 4):
        data = get(f"ablations/{i:02}.json")
        by_slot = defaultdict(dict)
        for c in data["calls"]:
            slot = by_slot[c["scenario"], c["excluded_reader"]]
            check(c["action"] not in slot, "duplicate ablation call")
            slot[c["action"]] = c
        costs = {k: sum(c[k] for c in data["calls"]) for k in TOKENS}
        fields(data, **costs, reader_removals=64, solo_calls=4 if ccpo else 0)
        totals.update(costs)
        group = rows[i:i+4]
        check(set(data["outcomes"]) == {r["episode"] for r in group}, "ablation group")
        for row in group:
            q, gold = tasks[row["problem"]]
            ep = row["episode"]
            hands = hands_for(q)
            removed = [route(by_slot.pop((ep, j)), q, gold, ep, offset, hands, excluded=j) for j in range(16)]
            solo = None
            if ccpo:
                action = "wave:1:answerer"
                c, = by_slot.pop((ep, None)).values()
                fields(c, action=action, seed=stable(stable(SEED, ep, action), "CCPO-solo") + offset,
                       temperature=0.7, cap=16)
                solo = score(parse(c["text"]), gold)[0]
            fields(data["outcomes"][ep], removed=removed, solo=solo)
            results[ep] = removed, solo
        check(not by_slot, "unused ablation calls")
    fields(summary["credit"], **totals, reader_removals=1024, solo_calls=64 if ccpo else 0)
    return results


def ablation_credit(rows, tasks, get, arm, offset, summary, history):
    ccpo = arm == "BL-CCPO"
    results = ablations(rows, tasks, get, ccpo, offset, summary)
    expected, moments, rewards = {}, defaultdict(list), []
    def z(k, x):
        h = history[k]
        scale = math.sqrt(h["variance"]) if h["variance"] > 1e-6 else 1.
        return (x - h["center"]) / (scale + 1e-6)

    for row in rows:
        joint = row["em"]
        removed, solo = results[row["episode"]]
        marginal = [joint - r for r in removed]
        if ccpo:
            for k, x in (("joint", joint), ("solo", solo), ("gain", joint - solo)):
                moments[k].append(x)
            for slot, x in enumerate(marginal):
                moments[str(slot)].append(x)
            if not history:
                rewards.append(marginal + [joint])
            else:
                trust = 1. / (1. + math.exp(max(-20., min(20., z("gain", 0.)))))
                answer = trust * z("joint", joint) + (1. - trust) * z("solo", solo)
                rewards.append([math.tanh(z(str(j), x)) for j, x in enumerate(marginal)] + [answer])
        else:
            process = defaultdict(list)
            for w in readouts(row):
                if VALUE.fullmatch(w["call"]["text"].strip()):
                    process[w["reader"]].append(w["posted"])
            reward = [0.9 * joint + 0.9 * x + 0.1 * mean(process[j] or [0]) for j, x in enumerate(marginal)]
            reward.append(0.9 * joint + 0.9 * mean(max(x, 0) for x in marginal))
            rewards.append(reward)
    if ccpo:
        new = {}
        for k, values in moments.items():
            now = {"center": mean(values), "variance": pvariance(values)}
            new[k] = {key: (0.99 * history[k][key] + 0.01 * val if history else val) for key, val in now.items()}
            new[k]["n"] = 64 * summary["step"]
        same(summary["credit"]["history"], new, "CCPO running moments")
    for i in range(0, len(rows), 4):
        scaled = [normalize([r[j] for r in rewards[i:i+4]]) for j in range(17)]
        for pos, row in enumerate(rows[i:i+4]):
            for w in readouts(row):
                c = w["call"]
                add_expected(expected, row, c, scaled[w["reader"]][pos] / (c["completion_tokens"] if ccpo else 1))
            for c in answers(row):
                add_expected(expected, row, c, scaled[16][pos] / (c["completion_tokens"] if ccpo else 1))
    return expected, {"removals": 1024, "solo": 64 if ccpo else 0}


def optimizer(rows, actions, expected, summary, keys, all_calls):
    lead = summary["arm"] == "BL-LEAD-8"
    counts = {k: Counter() for k in keys}
    check(len(expected) == len(all_calls), "missing credit")
    for entry in actions:
        ep, name = entry["episode"], entry["action"]
        key = ep, name
        task, c = all_calls[key]
        fields(entry, problem=task, seed=c["seed"], text=c["text"], factual=True,
               advantage=expected.pop(key), reader=None if name.endswith(":answerer") else int(name.split(":")[-1]))
        if not name.endswith(":answerer"):
            fields(entry, wave=int(name.split(":")[1]), share=entry["reader"])
        if lead or entry["advantage"] != 0:
            counts[task].update(actions=1, prompt_tokens=c["prompt_tokens"], completion_tokens=c["completion_tokens"])
    check(not expected, "missing logged advantages")
    total = Counter()
    steps = iter(summary["optimizer_steps"])
    zeros = 0
    for epoch in (1, 2):
        for i in (0, 4, 8, 12):
            group = keys[i:i+4]
            cost = Counter(actions=0, prompt_tokens=0, completion_tokens=0)
            for k in group:
                cost.update(counts[k])
            if epoch == 1:
                total.update(cost)
            step = next(steps)
            fields(step, tasks=group, epoch=epoch, **cost, cached_prompt_tokens=0)
            check(math.isfinite(step["loss"]) and math.isfinite(step["gradient_norm"]) and
                  step["gradient_norm"] >= 0, "non-finite optimization")
            if lead:
                fields(step, kl_coefficient=0.001)
                check(math.isfinite(step["mean_kl"]), "non-finite KL")
            else:
                check("kl_coefficient" not in step, "unexpected KL")
            zeros += int(step["gradient_norm"] == 0)
    check(next(steps, None) is None, "extra update")
    fields(summary["old_policy_scoring"], prompt_tokens=total["prompt_tokens"],
           completion_tokens=total["completion_tokens"], cached_prompt_tokens=0)
    return {"advantages": len(actions), "optimized": total["actions"], "zero_grad_steps": zeros}


def checkpoint(run, step, summary, latest):
    path = ADAPTER / run / f"update_{step}"
    saved = summary["checkpoint"]
    weights = "adapter_model.safetensors"
    cfg = "adapter_config.json"
    check(set(saved) == {weights, cfg} | ({"optimizer.pt"} if step < 8 else set()), "checkpoint contents")
    config = read(path / cfg, saved[cfg])
    fields(config, r=16, lora_alpha=32, lora_dropout=0., peft_type="LORA", bias="none")
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    check(set(config["target_modules"]) == targets, "LoRA target modules")
    if not latest:
        return "superseded"
    for name in saved:
        check(file_sha(path / name) == saved[name], f"checkpoint SHA-256 mismatch at {path / name}")
    with stream(path / weights) as f:
        size = int.from_bytes(f.read(8), "little")
        check(0 < size < 100_000_000, "bad adapter header")
        tensors = json.loads(f.read(size))
        tensors.pop("__metadata__", None)
        check(tensors, "empty LoRA checkpoint")
        modules, parts = set(), defaultdict(set)
        for name, tensor in tensors.items():
            prefix, target, lora, suffix = name.rsplit(".", 3)
            check(target in targets and lora in ("lora_A", "lora_B") and suffix == "weight",
                  "adapter tensor keys")
            check(tensor["shape"][0 if lora == "lora_A" else 1] == 16, "adapter rank")
            modules.add(target)
            parts[prefix, target].add(lora)
        check(modules == targets and all(len(v) == 2 for v in parts.values()), "missing LoRA pair")
    return "verified"


def row_signature(row, calls):
    sig = {}
    for name, c in calls.items():
        sig[name] = (digest(c["prompt_ids"]), digest(c["completion_ids"]), digest(c["text"]), c["seed"],
                     c["finish"], digest(c["sample_logprobs"]))
    return {"calls": sig, "board": digest([w["board"] for w in row["waves"]]), "answer": digest(row["answer"]),
            "em": row["em"], "f1": row["f1"]}


def verify_update(run, config, tasks, step, previous, latest, prompts):
    arm, index, offset = config["arm"], config["seed_index"], config["seed_offset"]
    keys = list(tasks)[(step - 1) * 16:step * 16]
    folder = TRAIN / run / f"update_{step}"
    summary = read(folder / "summary.json")
    fields(summary, arm=arm, seed_index=index, step=step, config_digest=digest(config), questions=keys, rollouts=64)
    for name, idx in (("before",step-1),("after",step)):
        state=summary[name]
        fields(state,parameters=256,steps=8*idx)
        check(all(re.fullmatch("[0-9a-f]{64}",state[k]) for k in ("weights","moments")), "parameter signature")
    if previous:
        same(summary["before"],previous["after"],"loaded adapter or Adam state changed")
    else:
        fields(summary["before"],weights="58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71",
               moments=sha(b""))
    files = {"rollout.json", "advantages.json"}
    if step == 1:
        files.add("padding.json")
    if arm == "BL-LEAD-8":
        files.add("lead_judges.json")
    elif arm.startswith("BL-"):
        files.update(f"ablations/{i:02}.json" for i in range(0, 64, 4))
    else:
        files.add("scores.json")
    check(set(summary["files"]) == files, "missing or extra summary files")

    def get(name):
        return read(folder / name, summary["files"][name])

    report = {"step": step, "summary_sha256": file_sha(folder / "summary.json"),
              "checkpoint": checkpoint(run, step, summary, latest)}
    if previous:
        check(summary["checkpoint"]["adapter_model.safetensors"] != previous["checkpoint"]["adapter_model.safetensors"]
              or not any(s["gradient_norm"] for s in summary["optimizer_steps"]), "unchanged trained adapter")
    if step == 1:
        parity = get("padding.json")
        fields(parity, outputs=64, passed=True, limit=0.02)
        check(parity["padded"] > 0 and 0 <= parity["right"]["mean"] <= 0.02 and
              parity["right"]["tokens"] >= 64, "right padding did not pass")
        report["right_padding"] = parity["right"]
    rollout = get("rollout.json")
    fields(rollout, group_size=4, seed_offset=offset, injection_chosen=[], injected=[],
           serving_step=step-1, model_runner="v1")
    stack = rollout["inference_stack"]
    fields(stack, model_revision=REV, tokenizer_revision=REV, dtype="bfloat16", seed=SEED, enable_lora=True,
           logprobs_mode="processed_logprobs", max_model_len=40960, async_scheduling=False,
           batch_invariant=False, shrink_split_k=1, submission="pause_enqueue_resume",
           shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
           batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876")
    rows, all_calls, signatures = rollout["rows"], {}, {}
    expected_keys = [(k, j) for k in keys for j in range(4)]
    for (key, j), row in zip(expected_keys, rows, strict=True):
        q, gold = tasks[key]
        ep = f"I8:C:train:{step}:16:{key}:{j}"
        fields(row, problem=key, episode=ep, cell=f"C:train:{step}", replicate=j, width=16, share_count=16)
        calls = factual_calls(row)
        route(calls, q, gold, ep, offset, hands_for(q), row=row, prompts=prompts)
        for action, c in calls.items():
            all_calls[ep, action] = key, c
        if step == 1:
            signatures[ep] = row_signature(row, calls)
    check(len({(name, c["seed"]) for (_, name), (_, c) in all_calls.items()}) == len(all_calls), "seed collision")
    costs = {t: sum(c[t] for _, c in all_calls.values()) for t in TOKENS}
    fields(rollout, calls_checked=len(all_calls), **costs)
    fields(summary["rollout_cost"], **costs)
    if not arm.startswith("BL-"):
        expected, credit = board_credit(arm, rows, tasks, get("scores.json"), summary, prompts)
    elif arm == "BL-LEAD-8":
        expected, credit = lead_credit(rows, get("lead_judges.json"), summary)
    else:
        history = previous["credit"]["history"] if previous and arm == "BL-CCPO" else {}
        expected, credit = ablation_credit(rows, tasks, get, arm, offset, summary, history)
    report.update(optimizer(rows, get("advantages.json")["outputs"], expected, summary, keys, all_calls))
    report.update(credit=credit, calls=len(all_calls), stack_sha256=digest(stack), tokens=costs,
                  rollouts=len(rows), optimizer_steps=len(summary["optimizer_steps"]))
    return summary, report, signatures


def compare(a, b):
    check(a.keys() == b.keys(), "different initial questions across arms")
    details, counts = [], Counter()
    for ep, row in a.items():
        peer = b[ep]
        diff = {k for k in ("board", "answer", "em", "f1") if row[k] != peer[k]}
        left, right = row["calls"], peer["calls"]
        changed = set(left) ^ set(right)
        if changed:
            diff.add("routing")
        for name in left.keys() & right.keys():
            for k, x, y in zip(("prompt", "completion", "text", "seed", "finish", "logprobs"),
                               left[name], right[name], strict=True):
                if x != y:
                    diff.add(k)
                    changed.add(name)
        if diff:
            details.append({"episode": ep, "different_fields": sorted(diff), "calls": sorted(changed)})
            counts.update(diff)
    return {"episodes": len(a), "exact_including_logprobs": len(a) - len(details),
            "different_trajectories": sum(d["different_fields"] != ["logprobs"] for d in details),
            "episode_differences": dict(counts), "details": details}


def run_audit(out, prompts):
    tasks, fixed = sources()
    out["training_data_and_code_sha256"] = digest(fixed)
    out["split_sha256"] = fixed["split_sha256"]
    out["checks"] = ["disjoint identifiers and fixed training order", "SHA-256s of code, data and committed files",
                     "empty initial board, label-free allocation, actions, seeds, caps, routing and acceptance",
                     "EM, F1 and action-level advantages from saved outputs",
                     "optimizer shard membership, action and token counts, finite step summaries",
                     "retained checkpoint hashes and LoRA metadata", "per-edit substitutions and board digests"]
    out["limits"] = ["No new model forwards, gradients or optimizer replay",
                     "Superseded checkpoint weights and optimizers may have been pruned",
                     "Compact ablation and judge records lack prompt IDs"]
    if not prompts.tokenizer:
        out["limits"].append("No prompt re-tokenization without --tokenizer")
    stacks = set()
    for seed in (1, 2, 3):
        initial = {}
        for arm in ARMS:
            run = f"{arm}-s{seed}"
            dest = TRAIN / run
            details = out["runs"][run] = {"updates": []}
            location = "config"
            try:
                committed = [i for i in range(1, 9) if present(dest / f"update_{i}" / "summary.json")]
                check(committed == list(range(1, len(committed) + 1)), "non-contiguous commits")
                if not present(dest / "config.json"):
                    check(not committed, "summary without config")
                    details["status"] = "pending"
                    continue
                config = read(dest / "config.json")
                same(config, dict(fixed, arm=arm, seed_index=seed, seed_offset=(seed - 1) * 1000),
                     "config, source, data or method mismatch")
                prev = None
                for step in committed:
                    location = f"update_{step}"
                    prev, item, signatures = verify_update(run, config, tasks, step, prev,
                                                          step == committed[-1], prompts)
                    details["updates"].append(item)
                    out["verified_updates"] += 1
                    out["verified_optimizer_steps"] += item["optimizer_steps"]
                    out["verified_rollouts"] += item["rollouts"]
                    stacks.add(item["stack_sha256"])
                    if step == 1:
                        initial[arm] = signatures
                details["status"] = "complete" if len(committed) == 8 else "incomplete"
                if len(committed) == 8:
                    out["complete_runs"] += 1
                print(run, details["status"], len(committed), flush=True)
            except Exception as exc:
                details["status"] = "failed"
                out["errors"].append(f"{run} {location} {type(exc).__name__} {exc}")
                print(out["errors"][-1], flush=True)
        for a, b in itertools.combinations(initial, 2):
            comparison = compare(initial[a], initial[b])
            out["initial_pairs"][f"s{seed} {a} vs {b}"] = comparison
            if comparison["details"]:
                out["review"].append(f"seed {seed} {a} vs {b} initial differences")
    if len(stacks) > 1:
        out["review"].append("Different inference stack signatures")
    out["retokenized_factual_prompts"] = prompts.checked
    if out["complete_runs"] == 3:
        check((out["verified_updates"], out["verified_optimizer_steps"], out["verified_rollouts"],
               len(out["initial_pairs"])) == (24, 192, 1536, 0), "incomplete aggregate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/verify_training.json"))
    cached = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub/models--Qwen--Qwen3.5-9B/snapshots" / REV
    parser.add_argument("--tokenizer", type=Path, default=cached if cached.is_dir() else None,
                        help="local Qwen3.5-9B snapshot, auto-detected under HF_HOME, never fetched")
    args = parser.parse_args()
    report = dict(schema=1, expected_runs=3, complete_runs=0, verified_updates=0, verified_rollouts=0,
                  verified_optimizer_steps=0, runs={}, errors=[], review=[], initial_pairs={},
                  verifier_sha256=file_sha(Path(__file__)))
    try:
        tokenizer = None
        if args.tokenizer:
            from transformers import AutoTokenizer
            check(args.tokenizer.name == REV and args.tokenizer.is_dir(), "expected pinned tokenizer directory")
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        run_audit(report, PromptCheck(tokenizer))
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__} {exc}")
    status = 1 if report["errors"] else 2 if report["complete_runs"] < 3 else 3 if report["review"] else 0
    report["status"] = ("pass", "fail", "incomplete", "review")[status]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=args.out.parent, delete=False) as f:
        json.dump(report, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, args.out)
    print(json.dumps({k: v for k, v in report.items() if k in
                      ("status", "complete_runs", "verified_updates", "errors", "review")}), flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())

