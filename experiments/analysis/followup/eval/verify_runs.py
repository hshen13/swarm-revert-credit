"""Offline CPU audit of complete MuSiQue blind evaluations after post-hoc scoring.

Run from the clean experiment root. Uses only the local tokenizer, adapter files
and records, never the GPU or an LLM. Reconstructs requests without labels, then
independently parses and grades. This is trace verification, not resampling.
"""
import argparse
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean, median
import string
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(Path.cwd() / "code"))
from clean_io import check, checkpoint_digest, commit, digest, lines, read, sha
from swarm import ours_v3
from swarm.ours_a13_relay import episode
from swarm.runtime import MODEL_CATALOG, ROOT, SEED, SYSTEM, snapshot
from swarm.tasks import TaskInput, stable_seed

BASE = "qwen35_9b"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SPLIT = "e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"
ARMS = ("S", "F-CS", "F-GS", "BL-SHARP", "BL-CCPO", "BL-LEAD-8")
TRAINED = {f"{a}-s{i}": (a, i) for a in ARMS for i in (1, 2, 3)}
SINGLE = {f"{m}-{n}": (m, n) for m in ("direct", "default", "thinking")
          for n in ((512 if m == "direct" else 1024), 4096, 8192)}
ALL = set(TRAINED) | set(SINGLE) | {"base"}
CODE = ("engine", "ours_a13_relay", "ours_v3", "ours_v4", "episodes", "tasks",
        "scoring", "runtime", "ours_a12", "ours_a42")
FIELDS = ("seconds", "prompt_tokens", "completion_tokens", "wall_seconds_per_item")
SIZES = {"train": 128, "dev": 50, "held": 300}
HERE = Path(__file__).resolve().parent


class Blind(TaskInput):
    def policy_input(self):
        return self


def data(path):
    spec = read(path)
    audit = read(path.with_name("split_audit.json"))
    check(sha(path) == SPLIT and audit["counts"] == SIZES, "wrong split or sizes")
    expected = {"split.json": SPLIT}
    for role in SIZES:
        for what in ("inputs", "labels"):
            name = f"{role}.{what}.jsonl"
            expected[name] = sha(path.parent / name)
    check(audit["files_sha256"] == expected, "frozen split file mismatch")
    check({k: len(v) for k, v in spec.items()} == SIZES and
          len(set().union(*spec.values())) == sum(SIZES.values()), "ID overlap")
    items, gold = {}, {}
    for role, ids in spec.items():
        check(audit["ids_sha256"][role] == sha256("\n".join(ids).encode()).hexdigest(), "ID order changed")
        inputs = list(lines(path.parent / f"{role}.inputs.jsonl"))
        labels = list(lines(path.parent / f"{role}.labels.jsonl"))
        check([x["id"] for x in inputs] == [x["id"] for x in labels] == ids, "misaligned input, labels or IDs")
        check(all(set(x) == {"id", "question", "evidence"} and x["evidence"] and
                  all("\n" in t for t in x["evidence"]) for x in inputs), "non-blind input")
        items[role] = [Blind(x["id"], "T1", x["question"], tuple(x["evidence"]), ()) for x in inputs]
        gold[role] = labels
    return spec, items, gold, expected


def normalized(s):
    words = re.sub(r"\b(?:the|an|a)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation))
    return " ".join(words.split())


def f1(a, b):
    if not a or not b or a in ("no", "yes", "no answer") or b in ("no", "yes", "no answer"):
        return float(a == b)
    x, y = a.split(), b.split()
    return 2 * sum(min(x.count(w), y.count(w)) for w in set(x)) / (len(x) + len(y))


def parse(text, swarm=False, thinking=False):
    if swarm:
        text = text.strip()
        if not re.fullmatch(r"(?i)answer:[ \t]*\S[^\r\n]*", text):
            return None
    elif (thinking and "</think>" not in text) or text.rfind("<think>") > text.rfind("</think>"):
        return None
    visible = re.sub(r"(?s)<\|channel>thought.*?<channel\|>", "", text.rpartition("</think>")[2])
    answer = None
    for line in visible.split("\n"):
        matched = re.fullmatch(r"(?i)[ \t]*(?:\*\*)?(?:final )?answer[ \t]*:(?:\*\*)?[ \t]*(.+)", line)
        if matched:
            answer = matched[1].strip().strip("*").strip() or None
    return answer


def grade(row, label):
    answer = row["answer"]
    aliases = {normalized(x) for x in label["answers"]}
    check(row["problem"] == label["id"] and aliases, "missing or mismatched gold")
    pred = None if answer is None else normalized(answer)
    detail = {"em": int(pred in aliases), "f1": 0.0 if pred is None else max(f1(pred, a) for a in aliases)}
    if "waves" in row:
        exact, hop = [], []
        i = label["last_hop_paragraph"]
        targets = set(map(normalized, label["last_hop_aliases"])) - {""}
        for card in row["waves"][-1]["board"]:
            value = normalized(card["value"])
            if value in aliases:
                exact.append(card["wave"])
            if card["paragraph"] == i and any(f" {x} " in f" {value} " for x in targets):
                hop.append(card["wave"])
        detail.update(exact_first_wave=min(exact, default=0), hop_first_wave=min(hop, default=0),
                      reader_calls=sum(len(w["readers"]) for w in row["waves"]),
                      accepted_cards=len(row["waves"][-1]["board"]))
    else:
        detail["unclosed_reasoning"] = row["call"]["thinking"] and "</think>" not in row["call"]["text"]
    return {k: row[k] for k in (*FIELDS, "problem", "cut", "calls", "cut_calls",
                                 "parsable", "cached_prompt_tokens")} | detail


def summary(rows):
    return {f"mean_{k}": mean(r[k] for r in rows) for k in FIELDS} | {
        "n": len(rows), "cut": sum(r["cut"] for r in rows),
        "unparsable": sum(not r["parsable"] for r in rows)}


def exported(checkpoint):
    # Mirror the documented key rename independently using only CPU tensors.
    from safetensors import safe_open
    from safetensors.torch import save
    old = "base_model.model.model.layers."
    new = "base_model.model.model.language_model.layers."
    with safe_open(checkpoint / "adapter_model.safetensors", framework="pt", device="cpu") as f:
        check(f.keys() and all(k.startswith(old) for k in f.keys()), "non-Qwen PEFT tensors")
        weights = {new + k[len(old):]: f.get_tensor(k) for k in f.keys()}
        blob = save(weights, metadata=f.metadata())
    return {"adapter_config.json": sha(checkpoint / "adapter_config.json"),
            "adapter_model.safetensors": sha256(blob).hexdigest()}


@lru_cache(maxsize=32)
def training(arm, ids):
    name, seed = TRAINED[arm]
    dest = ROOT / "results/clean_train" / arm
    path = ROOT / "adapters/clean_train" / arm / "update_8"
    cfg = read(dest / "config.json")
    required = dict(arm=name, seed_index=seed, seed_offset=(seed-1)*1000, base_seed=20261126,
                    base=BASE, base_revision=REV, split_sha256=SPLIT, ordered_train_digest=digest(ids),
                    updates=8, optimizer_steps_per_update=8, questions_per_update=16,
                    rollouts_per_question=4, width=16, temperature=0.7, reader_cap=32, answerer_cap=16,
                    initial_board=[], allocation="one shuffle, no support labels")
    check(required.items() <= cfg.items(), f"{arm} training configuration mismatch")
    for step in range(1, 9):
        info = read(dest / f"update_{step}/summary.json")
        questions = list(ids[16*(step-1):16*step])
        check(info["config_digest"] == digest(cfg) and info["arm"] == name and
              info["seed_index"] == seed and info["step"] == step and info["questions"] == questions
              and info["rollouts"] == 64, f"{arm} train order or update mismatch")
        check([(s["epoch"], s["tasks"]) for s in info["optimizer_steps"]] ==
              [(epoch, questions[i:i+4]) for epoch in (1, 2) for i in range(0, 16, 4)], "optimizer schedule changed")
    actual = checkpoint_digest(path)
    check(info["checkpoint"] == actual, f"{arm} final trained weights changed")
    return actual, exported(path), {"checkpoint": str(path.relative_to(ROOT)), "sha256": actual,
                                    "training_config_digest": digest(cfg)}


def tokenizer_setup():
    from transformers import AutoTokenizer
    folder = snapshot(BASE)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    eos = read(folder / "generation_config.json").get("eos_token_id") if (folder / "generation_config.json").exists() else None
    if eos is None:
        cfg = read(folder / "config.json")
        eos = cfg.get("text_config", {}).get("eos_token_id", cfg.get("eos_token_id"))
    candidates = (eos if isinstance(eos, list) else [eos]) + [tok.eos_token_id]
    return tok, list(dict.fromkeys(x for x in candidates if x is not None))


class Requests:
    def __init__(self, tokenizer, stops):
        self.tok, self.stops = tokenizer, stops
        self.pairs = {}
        self.legacy = read(ours_v3.PLAN) if ours_v3.PLAN.is_file() else {
            "prompts": {"reference_default_suffix": "\nDo the parts one by one, then answer the task. "},
            "reference_settings": {BASE: {"no_thinking_cap": 512, "default_cap": 1024}}}
        self.template = {}
        for flag in (False, True):
            ids = self.render(SYSTEM, "Problem:\nSynthetic template check.", flag)
            tail = self.tok.decode(ids[-32:], skip_special_tokens=False)
            check((tail.rfind("<think>") > tail.rfind("</think>")) == flag, "bad template")
            self.template[str(flag)] = {"sha256": digest(ids), "tail": tail, "prefix_state": "open" if flag else "closed"}

    def render(self, system, text, flag):
        return list(self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": text}],
            tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=flag))

    @lru_cache(maxsize=24000)
    def rendered(self, system, text, flag):
        ids = self.render(system, text, flag)
        return digest(ids), len(ids)

    def call(self, q, c, meta, trained, single):
        check(q.input_ids is None and q.stop_text is None, "nonstandard request")
        fingerprint, n = self.rendered(q.system if q.system is not None else SYSTEM, q.text, q.thinking)
        req = dict(action=q.action, seed=q.seed, cap=q.cap, thinking=q.thinking, prompt_tokens=n, temperature=0.7)
        check(req.items() <= c.items() and req.items() <= meta.items() and meta["problem"] == q.problem and
              meta["adapter"] == trained and (not trained or q.adapter) and meta["prompt_sha256"] == fingerprint,
              f"request mismatch {q.problem}/{q.action}")
        size = c["completion_tokens"]
        check(c["finish"] in ("stop", "length") and 0 < size <= q.cap and n+q.cap <= 40960 and
              0 <= c["cached_prompt_tokens"] <= n and c["end"] >= c["start"] and
              all(c[k] == meta[k] for k in ("cached_prompt_tokens", "finish", "completion_tokens")),
              "invalid request accounting")
        check(re.fullmatch("[a-f0-9]{64}", meta["completion_sha256"]), "missing completion digest")
        if single:
            ids = c["completion_ids"]
            check(size == len(ids) and digest(ids) == c["completion_sha256"], "reference completion IDs")
            shown = ids[:-1] if ids[-1] in self.stops else ids
            check(self.tok.decode(shown, skip_special_tokens=False) == c["text"], "reference text/IDs mismatch")
        else:
            # Compact swarm traces keep text + original token digests. Decoding is
            # many-to-one, so noncanonical tokenizations are reported separately.
            ids = self.tok.encode(c["text"], add_special_tokens=False)
            candidates = [ids] + [ids+[i] for i in self.stops]
            return any(len(x) == size and digest(x) == meta["completion_sha256"] for x in candidates)
        return True

    def paired(self, key, value):
        check(self.pairs.setdefault(key, value) == value, f"unpaired prompts or seeds {key}")

    def single(self, item, row, mode, cap):
        legacy = "no_thinking" if mode == "direct" else "default"
        q = ours_v3.reference_request(BASE, legacy, item, self.legacy)
        check(not q.thinking, "old reference mode changed")
        q = replace(q, cap=cap, thinking=mode=="thinking")
        c = row["call"]
        self.call(q, c, c, False, True)
        settings = digest(asdict(replace(q, cap=0)))
        check(c["request_without_cap_sha256"] == settings, "request settings mismatch")
        self.paired((item.id, mode), (settings, c["prompt_sha256"]))
        self.paired((item.id, "prompt-"+legacy), digest(asdict(replace(q, cap=0, thinking=False))))
        check(row["unclosed_reasoning"] == (q.thinking and "</think>" not in c["text"]) and
              row["seconds"] == c["sequence_end"] - c["start"], "reference output or timing mismatch")
        return [c], parse(c["text"], thinking=q.thinking), 0

    def swarm(self, item, row, trained):
        indices = list(range(len(item.evidence)))
        random.Random(stable_seed(SEED, item.id, 16, "evidence")).shuffle(indices)
        hands = [indices[i::16] for i in range(16)]
        check(not item.supporting and digest(hands) == row["allocation_sha256"] and
              not row["waves"][0]["board_before"] and row["replicate"] == 0, "deal or injected starting board")
        metadata = row["generated_calls"]
        calls = iter(metadata)
        flow = episode(item, 16, train_answerer=trained, triggered_relay=True, initial_board=(), score_outcome=False)
        queries = next(flow)
        unmatched = 0
        while True:
            wave = int(queries[0].action.split(":")[1])
            entry = row["waves"][wave-1]
            answering = queries[0].action.endswith(":answerer")
            replies = [entry["answerer"]] if answering else [r["call"] for r in entry["readers"]]
            for q, c in zip(queries, replies, strict=True):
                meta = next(calls)
                check(q.cap == (16 if answering else 32) and not q.thinking, "swarm settings drift")
                unmatched += not self.call(q, c, meta, trained, False)
                if wave == 1:
                    self.paired((item.id, q.action), (meta["prompt_sha256"], q.seed, q.cap))
            try:
                queries = flow.send(replies)
            except StopIteration as stop:
                rebuilt = stop.value
                break
        check(next(calls, None) is None and len(row["waves"][0]["readers"]) == 16, "swarm call count")
        check(all(row[k] == x for k, x in rebuilt.items() if k not in ("em", "f1")), "swarm replay drift")
        check(all(c["paragraph"] in hands[c["reader"]] for c in row["waves"][-1]["board"]), "card ownership")
        return metadata, parse(row["waves"][-1]["answerer"]["text"], swarm=True), unmatched


def audit_one(folder, reqs, partition, fingerprints):
    spec, items, labels, hashes = partition
    p = read(folder / "plan.json")
    arm, role = p["arm"], p["role"]
    check(arm in ALL and role in ("dev", "held"), "unexpected arm or role")
    mode, cap = SINGLE.get(arm, ("swarm", None))
    trained = arm in TRAINED
    checkpoint, export, provenance = training(arm, tuple(spec["train"])) if trained else (None, None, {})
    size = 8 if arm in SINGLE else 1
    expected = dict(version=1, role=role, model=BASE, revision=REV, adapter=checkpoint,
                    batch_size=size, mode=mode, cap=cap, thinking=mode=="thinking", ids=spec[role],
                    split_sha256=SPLIT, inputs_sha256=hashes[role+".inputs.jsonl"],
                    driver_sha256=sha(HERE/"run_eval.py"), io_sha256=sha(HERE/"clean_io.py"),
                    source_sha256=fingerprints)
    check(expected.items() <= p.items(), f"configuration, checkpoint or code mismatch {arm}")
    stack = read(folder/"stack.json")
    v = stack["stack"]
    options = {"async_scheduling": False,
               "logits_processors": ["swarm.ours_a16_logits:FirstTokenProcessor"]}
    required = dict(framework="vllm", model_revision=REV, tokenizer_revision=REV, seed=20261126,
                    dtype="bfloat16", stop_token_ids=reqs.stops, enable_lora=True,
                    enable_prefix_caching=True, max_model_len=40960, batch_invariant=False, shrink_split_k=1, submission="pause_enqueue_resume",
           shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
           batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876", **options)
    check(required.items() <= v.items() and stack["template"] == reqs.template, "engine or template drift")
    reqs.paired(("stack",), v)
    width = len(spec[role])
    files = [folder/"batches"/f"{i+1:04}.json" for i in range((width+size-1)//size)]
    check(sorted((folder/"batches").glob("*.json")) == files, "missing or extra prediction batches")
    result = []
    sessions = {}
    unmatched, num_calls = 0, 0
    for i, path in enumerate(files):
        batch = read(path)
        rows = batch["rows"]
        check(batch["plan_id"] == digest(p) and digest(rows) == batch["sha256"], "bad batch digest")
        check([r["problem"] for r in rows] == spec[role][i*size:i*size+size], "ID, coverage or order drift")
        check(len({r["wall_seconds_per_item"] for r in rows}) == 1, "batch timing inconsistent")
        sid = batch["session"]
        check(re.fullmatch("[0-9a-f]{32}", sid), "invalid session ID")
        if sid not in sessions:
            sf = folder/"sessions"/(sid+".json")
            s = read(sf)
            check(s["export"] == export and s["from_batch"] == i+1 and
                  s["load_seconds"] >= 0 and s["started_utc"] > 0, "wrong session or serving export")
            sessions[sid] = sha(sf)
        for j, row in enumerate(rows, i*size):
            item = items[role][j]
            check(not set(row).intersection(("em", "f1", "supporting", "gold", "answers")), "label in raw data")
            if arm in SINGLE:
                meta, answer, misses = reqs.single(item, row, mode, cap)
            else:
                meta, answer, misses = reqs.swarm(item, row, trained)
            unmatched += misses
            num_calls += len(meta)
            cut = sum(c["finish"] == "length" for c in meta)
            check(row["answer"] == answer and row["parsable"] == (answer is not None), "parse drift")
            check(row["cut_calls"] == cut and row["cut"] == bool(cut) and row["calls"] == len(meta),
                  "call or truncation accounting drift")
            check(all(row[k] == sum(c[k] for c in meta)
                      for k in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")), "token totals drift")
            check(all(math.isfinite(row[k]) and row[k] >= 0 for k in FIELDS), "invalid timing or counts")
            result.append(grade(row, labels[role][j]))
    end = dict(arm=arm, plan_id=digest(p), batch_sha256=[sha(f) for f in files],
               stack_sha256=sha(folder/"stack.json"), **summary(result))
    check(read(folder/"generated.json") == end, f"generation manifest mismatch {arm}")
    scores = dict(arm=arm, role=role, plan_id=digest(p), predictions_sha256=sha(folder/"generated.json"),
                  labels_sha256=hashes[role+".labels.jsonl"], rows=result, **summary(result),
                  em=mean(x["em"] for x in result), f1=mean(x["f1"] for x in result),
                  correct=sum(x["em"] for x in result), median_seconds=median(x["seconds"] for x in result))
    saved = read(folder/"scores.json")
    check(scores == saved, f"independent row or aggregate score mismatch {arm}")
    return dict(arm=arm, role=role, n=width, correct=scores["correct"], em=scores["em"], f1=scores["f1"],
                requests=num_calls, swarm_noncanonical_or_unverified=unmatched, plan_id=digest(p),
                sessions=len(sessions), sessions_digest=digest(sessions), export=export,
                generated_sha256=scores["predictions_sha256"], scores_sha256=sha(folder/"scores.json"),
                **provenance)


def verify(runs, split, allow_subset=False):
    training.cache_clear()
    check(__debug__ and SEED == 20261126 and MODEL_CATALOG[BASE]["revision"] == REV, "unfrozen runtime")
    paths = sorted(path.parent for path in runs.rglob("plan.json"))
    check(paths, "no plans found")
    keys = [(read(path/"plan.json")["role"], read(path/"plan.json")["arm"]) for path in paths]
    held = [path for path, (role, _) in zip(paths, keys) if role == "held"]
    check(len(keys) == len(set(keys)), "duplicate arm")
    check(allow_subset or {a for role,a in keys if role == "held"} == ALL, "expected 28 held runs")
    for name in ("scores.json", "generated.json", "stack.json"):
        check({p.parent for p in runs.rglob(name)} == set(paths), f"missing or orphaned {name}")
    partition = data(split)
    fingerprints = {name: sha(ROOT/"code/swarm"/(name+".py")) for name in CODE}
    reqs = Requests(*tokenizer_setup())
    report = []
    for path in paths:
        print(f"Verifying {path}", flush=True)
        report.append(audit_one(path, reqs, partition, fingerprints))
    precedence = None if not held else (
        max((p/"generated.json").stat().st_mtime_ns for p in held) <=
        min((p/"scores.json").stat().st_mtime_ns for p in held))
    noncanonical = sum(r["swarm_noncanonical_or_unverified"] for r in report)
    full = len(held) == len(ALL)
    return dict(passed=True, full_held_inventory=full, n_runs=len(report), n_held_arms=len(held),
                n_questions=sum(r["n"] for r in report), requests=sum(r["requests"] for r in report),
                split_sha256=SPLIT, split_audit_sha256=sha(split.with_name("split_audit.json")),
                verifier_sha256=sha(Path(__file__)), model_revision=REV, source_sha256=fingerprints,
                all_held_generation_mtimes_before_scoring=precedence,
                swarm_noncanonical_or_unverified=noncanonical,
                limitations=["File times are corroboration only. They cannot prove blinding or scoring order.",
                             "No GPU resampling. Swarm traces retain text and token digests. Noncanonical tokenizations may be unrecoverable."],
                runs=report, warnings=(["Held score timestamps precede final generation. Check the original logs."]
                                       if precedence is False else []) +
                                      ([f"{noncanonical} swarm completions do not round-trip to the stored token hashes."]
                                       if noncanonical else []))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-subset", action="store_true", help="Audit only the complete arms under --runs")
    args = p.parse_args()
    report = verify(args.runs, args.split, args.allow_subset)
    commit(args.out, report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("runs", "source_sha256")}), flush=True)
