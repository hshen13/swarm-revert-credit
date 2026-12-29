"""Out-of-distribution transfer diagnostic. Complete the entire response table before scoring."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path.cwd()
OLD = ROOT.parent.parent / "clean_qa_20261221"
HERE = Path(__file__).resolve().parent
DEST = ROOT / "results" / "worlds"
sys.path[:0] = [str(ROOT / d) for d in ("eval", "code", "", "mechanism")]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_XET="1")
from clean_io import check, checkpoint_digest, commit, digest, read, sha
import binding_worlds as bw

MODEL = "qwen35_9b"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SYSTEM = "Solve the task by following the instructions for your assigned role."
FITTED = ("S", "F-GS", "F-CS")
ARMS = ("base",) + tuple(f"{k}-s{i}" for k in FITTED for i in range(1, 4))
REGIMES = ("relay", "blind", "rotated", "oracle", "full", "swapped_sender")
CAP, BATCH, SEED = 16, 32, 20261224
PUBLIC = "f71e4428f9ae59e3173efb6fc9c839f55100ecaaece974ba4e277853359f249f"
N = 1344


def check_frozen():
    check(ROOT.resolve() == ROOT and HERE == ROOT / "mechanism", "use the deployed mechanism root as cwd")
    check((ROOT / "tmp").resolve() == ROOT / "tmp" and (ROOT / "tmp").is_dir(), "tmp directory")
    check(DEST.resolve() == DEST and DEST != OLD, "unexpected output root")
    check((ROOT / "freeze.sha256").stat().st_size > 0, "empty freeze")
    subprocess.run(["sha256sum", "--quiet", "-c", "freeze.sha256"], check=True, cwd=ROOT)


def references():
    path = HERE / "world_adapters.json"
    check(sha(path) == "aff9fc281f46965caf5def8f7b1c6b090e35f971eb0275422b7d0d0fbbf333af",
          "unexpected checkpoint manifest")
    refs = read(path)
    check(set(refs) == set(ARMS[1:]), "missing source adapters")
    return refs


def source(arm):
    check(arm in ARMS[1:], "invalid arm")
    return OLD / "adapters" / "clean_train" / arm / "update_8"


def all_visible(public):
    """One fresh single model receives both sets of facts and the same output instruction."""
    s, r = public["sender"].splitlines(), public["receiver"].splitlines()
    check(len(s) == 4 and len(r) == 7 and s[0] == r[0] and r[-2] == "Relay: NONE", "stimulus")
    return "\n".join([*s[:3], *r[1:5], r[-1]])


def public_bank():
    # The physical response table includes all four keys AND no key, even if the
    # sender never produces one. No sender output, world index or gold selects a call.
    check(sha(HERE / "binding_manifest.json") ==
          "8d2d453e3deea222c073ad63d5c4690757a1b4ef86fa8c2602216097758f0c1b", "world manifest")
    blocks = [[c.public() for c in block.cases] for block in bw.generate("test")]
    check(digest(blocks) == PUBLIC and len(blocks) == 64, "public test prompts changed")
    roles = {name: set() for name in ("receiver", "sender", "full")}
    for records in blocks:
        check(len(records) == 8 and len({s["receiver"] for s in records}) == 1, "receiver leak")
        text = records[0]["receiver"]
        routes = re.findall(r"^Route ([A-Z]{6}) leads to destination [A-Z]{6}\.$", text, re.M)
        check(len(routes) == len(set(routes)) == 4, "non-bijective input")
        roles["receiver"].update(bw.deliver(text, key) for key in [None, *routes])
        for entry in records:
            roles["sender"].add(entry["sender"])
            roles["full"].add(all_visible(entry))
    check([len(v) for v in roles.values()] == [320, 512, 512], "incomplete prompt bank")
    # Order is determined by visible text alone. Roles have disjoint batches.
    jobs = [(role, text) for role, pool in roles.items() for text in sorted(pool, key=digest)]
    check(len({text for role, text in jobs}) == N and N % BATCH == 0, "prompt overlap")
    return jobs


def plan(jobs, refs):
    from swarm.runtime import MODEL_CATALOG
    from swarm.ours_v3 import PROMPTS
    check(MODEL_CATALOG[MODEL]["revision"] == REV and PROMPTS["system"] == SYSTEM, "model or system")
    for arm in ARMS[1:]:
        check(checkpoint_digest(source(arm)) == refs[arm]["archive"], "checkpoint drift " + arm)
    return {"schema": 1, "diagnostic": bw.VERSION, "split": "test", "arms": list(ARMS),
            "adapter_sha256": refs, "model_revision": REV, "system": SYSTEM,
            "native_thinking": False, "temperature": 0., "seed": SEED, "limit": CAP,
            "batch": BATCH, "n_prompts_per_arm": N, "n_test_blocks": 64,
            "regimes": list(REGIMES), "public_sha256": PUBLIC, "ordered_prompts_sha256": digest(jobs),
            "freeze_sha256": sha(ROOT / "freeze.sha256"),
            "sources": {p.name: sha(p) for p in [Path(__file__), HERE / "binding_worlds.py",
                       ROOT / "eval" / "clean_io.py", *[ROOT / "code" / "swarm" / f"{name}.py"
                       for name in ("engine", "runtime", "ours_a12", "ours_a42", "ordered_batch_v2")]]}}


@dataclass
class Runtime:
    tokenizer: object
    stops: list
    prompts: dict


def runtime(jobs):
    # Importing verify_runs here would hide the GPU. Build the CPU reference directly.
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    path = snapshot(MODEL)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    generation = path / "generation_config.json"
    eos = read(generation).get("eos_token_id") if generation.is_file() else None
    if eos is None:
        cfg = read(path / "config.json")
        eos = cfg.get("text_config", {}).get("eos_token_id", cfg.get("eos_token_id"))
    ids = (eos if isinstance(eos, list) else [eos]) + [tok.eos_token_id]
    stops = list(dict.fromkeys(x for x in ids if x is not None))
    prompts = {}
    for _, text in jobs:
        tokens = list(tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False))
        tail = tok.decode(tokens[-24:], skip_special_tokens=False)
        check(tail.rfind("</think>") > tail.rfind("<think>") and len(tokens) + CAP <= 40960,
              "unexpected chat template")
        prompts[text] = (len(tokens), digest(tokens))
    check(len(set(prompts.values())) == len(jobs) and stops, "token collision or missing stop")
    return Runtime(tok, stops, prompts)


def req(role, text, arm):
    from swarm.engine import Request
    # Only the public text and the fixed system string enter the chat template.
    key = digest(text)
    return Request(key, "parcel-relay", role, text, SEED, CAP, thinking=False,
                   adapter=arm != "base", system=SYSTEM, temperature=0.)


def metadata(role, text, arm, rt):
    length, fingerprint = rt.prompts[text]
    return dict(problem=digest(text), episode="parcel-relay", action=role, seed=SEED, cap=CAP,
                thinking=False, adapter=arm != "base", temperature=0., prompt_tokens=length,
                prompt_sha256=fingerprint)


def serial(call):
    keep = ("problem", "episode", "action", "seed", "cap", "thinking", "adapter", "temperature",
            "prompt_tokens", "cached_prompt_tokens", "completion_tokens", "completion_ids", "finish", "text")
    return {k: call[k] for k in keep} | {"prompt_sha256": digest(call["prompt_ids"])}


def decode_check(record, role, text, arm, rt):
    expect = metadata(role, text, arm, rt)
    rest = {"cached_prompt_tokens", "completion_tokens", "completion_ids", "finish", "text"}
    check(set(record) == set(expect) | rest and all(record[k] == v for k, v in expect.items()),
          "invalid prompt, identity or unsealed field")
    ids = record["completion_ids"]
    check(type(ids) is list and all(type(x) is int and x >= 0 for x in ids)
          and 0 < len(ids) == record["completion_tokens"] <= CAP, "completion length")
    check(0 <= record["cached_prompt_tokens"] <= expect["prompt_tokens"], "cache accounting")
    check(record["finish"] in ("length", "stop") and
          (record["finish"] != "length" or len(ids) == CAP), "finish")
    visible = ids[:-1] if ids[-1] in rt.stops else ids
    check(record["text"] == rt.tokenizer.decode(visible, skip_special_tokens=False), "decode mismatch")


def chunks(jobs):
    return [jobs[i:i + BATCH] for i in range(0, len(jobs), BATCH)]


def batch_path(arm, number):
    return DEST / "batches" / arm / f"{number:04d}.json"


def batch_data(pid, arm, i, calls):
    return {"plan": pid, "arm": arm, "index": i, "adapter_id": ARMS.index(arm),
            "records": calls, "records_sha256": digest(calls)}


def validate_batch(batch, pid, arm, i, ordered, rt):
    rows = batch["records"]
    check(batch == batch_data(pid, arm, i, rows) and len(rows) == len(ordered), "batch mismatch")
    for row, (role, text) in zip(rows, ordered, strict=True):
        decode_check(row, role, text, arm, rt)
    return rows


@contextmanager
def staged(arm, refs):
    if arm == "base":
        yield None
        return
    from swarm.ours_a42 import qwen_serving_adapter
    with tempfile.TemporaryDirectory(prefix="parcel-", dir=ROOT / "tmp") as directory:
        stage = Path(directory)
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(source(arm) / filename, stage / filename)
        check(checkpoint_digest(stage) == refs[arm]["archive"], "staged adapter changed")
        export = qwen_serving_adapter(stage)
        check(export.resolve() == stage / "vllm" and checkpoint_digest(export) == refs[arm]["serving"],
              "serving export mismatch")
        yield export


def ensure_active(engine, arm, export):
    if arm == "base":
        check(engine.lora is None, "base accidentally adapted")
    else:
        check(engine.lora is not None and engine.lora.lora_int_id == ARMS.index(arm)
              and Path(engine.lora.lora_path) == export, "wrong LoRA identity")


def guard():
    check(not any(p.exists() for p in [ROOT / "STOP", DEST / "STOP", DEST / "seal.json",
                                       DEST / "scores.json", DEST / "block_scores.json"]),
          "stop requested, sealed, or scoring already started")


def generate(jobs, refs, payload, rt):
    from swarm.ours_a12 import resident_engine, select_adapter
    guard()
    commit(DEST / "plan.json", payload)
    pid, batches = digest(payload), chunks(jobs)
    engine = None
    try:
        for arm in ARMS:
            pending = []
            for i, selection in enumerate(batches):
                target = batch_path(arm, i)
                if target.exists():
                    validate_batch(read(target), pid, arm, i, selection, rt)
                else:
                    pending.append(i)
            if not pending:
                print(arm, "already generated", flush=True)
                continue
            guard()
            if engine is None:
                engine = resident_engine(MODEL, async_scheduling=False,
                    logits_processors=["swarm.ours_a16_logits:FirstTokenProcessor"])
                check(engine.stops == rt.stops and not engine.prime_shared_prefixes, "stop/template drift")
                commit(DEST / "stack.json", engine.stack)
            with staged(arm, refs) as export:
                if export is None:
                    check(engine.reset_cache(), "base reset")
                else:
                    select_adapter(engine, export, ARMS.index(arm))
                ensure_active(engine, arm, export)
                commit(DEST / "adapters" / f"{arm}.json",
                       {"arm": arm, "adapter_id": ARMS.index(arm), "export": checkpoint_digest(export),
                        "plan": pid, "stack": sha(DEST / "stack.json")})
                for i in pending:
                    guard()
                    ensure_active(engine, arm, export)
                    selection = batches[i]
                    requests = [req(role, text, arm) for role, text in selection]
                    calls = engine.generate(requests, temperature=0.)
                    rows = [serial(call) for call in calls]
                    blob = batch_data(pid, arm, i, rows)
                    validate_batch(blob, pid, arm, i, selection, rt)
                    commit(batch_path(arm, i), blob)
                    if (i + 1) % 10 == 0 or i == pending[-1]:
                        print(f"{arm} batch {i+1}/{len(batches)} saved", flush=True)
    finally:
        if engine is not None:
            engine.close()
    print("all arms generated, run seal separately", flush=True)


def inventory(jobs, refs, payload, rt):
    check(read(DEST / "plan.json") == payload, "plan mismatch")
    stack = read(DEST / "stack.json")
    check(stack["model_revision"] == REV and stack["stop_token_ids"] == rt.stops
          and stack["enable_lora"] and stack["async_scheduling"] is False, "runtime mismatch")
    pid, batches = digest(payload), chunks(jobs)
    required = {batch_path(a, i) for a in ARMS for i in range(len(batches))}
    check(set((DEST / "batches").rglob("*.json")) == required, "incomplete or extra batches")
    files = [DEST / "plan.json", DEST / "stack.json"]
    all_rows = {}
    for arm in ARMS:
        meta = DEST / "adapters" / f"{arm}.json"
        check(read(meta) == {"arm": arm, "adapter_id": ARMS.index(arm), "plan": pid,
                            "export": None if arm == "base" else refs[arm]["serving"],
                            "stack": sha(DEST / "stack.json")}, "adapter receipt")
        files.append(meta)
        bank = {}
        for i, selected in enumerate(batches):
            path = batch_path(arm, i)
            rows = validate_batch(read(path), pid, arm, i, selected, rt)
            for (_, text), row in zip(selected, rows, strict=True):
                bank[text] = row
            files.append(path)
        check(len(bank) == N, "missing response")
        all_rows[arm] = bank
    receipt = {"plan": pid, "arms": list(ARMS), "requests": len(ARMS) * N,
               "files": {str(f.relative_to(DEST)): sha(f) for f in files}}
    return receipt, all_rows


def block_results(block, bank):
    # Called only after checking the complete seal. No further model access.
    answers = {regime: {} for regime in REGIMES}
    cases = block.cases
    routes = {q.id: q.relay(bank[q.reader("sender")]["text"]) for q in cases}
    valid = {v for _, v in cases[0].mapping}
    by_condition = {(c.world, c.nuisance): c for c in cases}
    foil_matches = 0
    for c in cases:
        other = by_condition[(c.world + 1) % 4, c.nuisance]
        check(c.foil == other.binding and c.gold != other.gold, "foil mismatch")
        prompts = {"blind": c.reader("receiver"), "relay": c.receiver_prompt(routes[c.id]),
                   "rotated": c.receiver_prompt(c.foil), "oracle": c.receiver_prompt(c.binding),
                   "swapped_sender": c.receiver_prompt(routes[other.id]), "full": all_visible(c.public())}
        for name, prompt in prompts.items():
            answers[name][c.id] = bank[prompt]["text"].strip()
        foil_matches += other.score(answers["rotated"][c.id])
    scores = {}
    for regime, replies in answers.items():
        result = bw.evaluate_block(block, replies)
        result["valid_destination"] = sum(r in valid for r in replies.values()) / len(cases)
        scores.update({regime + "." + k: v for k, v in result.items()})
    scores["sender.valid"] = sum(r != "NONE" for r in routes.values()) / len(cases)
    scores["sender.correct"] = sum(routes[c.id] == c.binding for c in cases) / len(cases)
    scores["rotated.counterfactual_em"] = foil_matches / len(cases)
    check(scores["blind.em"] <= .25 and scores["blind.target_pair_both_correct"] == 0
          and scores["rotated.counterfactual_em"] == scores["oracle.em"], "control violation")
    return scores


def summarize_banks(all_rows):
    import numpy as np
    check(tuple(all_rows) == ARMS, "arm order")
    # These verification routines open generated reference answers, never run pre-seal.
    bw.verify()
    blocks = list(bw.generate("test"))
    check(len(blocks) == 64, "expected 64 independent blocks")
    by_arm = {arm: [block_results(block, all_rows[arm]) for block in blocks] for arm in ARMS}
    names = list(by_arm["base"][0])
    data = {a: {m: np.array([b[m] for b in rows], dtype=float) for m in names}
            for a, rows in by_arm.items()}
    for arm in FITTED:
        data[arm] = {m: sum(data[f"{arm}-s{i}"][m] for i in range(1, 4)) / 3 for m in names}
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(64, size=(10000, 64), dtype=np.int64)

    def contrast(d):
        lo, hi = np.quantile(d[idx].mean(axis=1), [.025, .975], method="linear")
        return [float(100 * d.mean()), float(100 * lo), float(100 * hi)]

    differences = {}
    for arm in ("base", *FITTED):
        for control in ("blind", "rotated", "oracle", "full", "swapped_sender"):
            differences[f"{arm} relay - {control}"] = contrast(data[arm]["relay.em"] -
                                                                 data[arm][control + ".em"])
    for a, b in [("S", "F-CS"), ("S", "F-GS"), ("F-CS", "F-GS"), ("S", "base")]:
        for metric in ("relay.em", "sender.correct", "oracle.em", "full.em",
                       "relay.target_pair_both_correct", "relay.nuisance_pair_both_correct"):
            differences[f"{a} - {b} {metric}"] = contrast(data[a][metric] - data[b][metric])
    costs = {}
    for arm, bank in all_rows.items():
        costs[arm] = {}
        for role in ("sender", "receiver", "full"):
            calls = [row for row in bank.values() if row["action"] == role]
            costs[arm][role] = {"calls": len(calls), "cut": sum(r["finish"] == "length" for r in calls),
                                "input_tokens": sum(r["prompt_tokens"] for r in calls),
                                "output_tokens": sum(r["completion_tokens"] for r in calls)}
    return {"block_ids": [b.id for b in blocks], "by_arm": by_arm}, {
        "design": "Exploratory synthetic transfer with fixed checkpoints. No new fitting.",
        "units": "Means are fractions. Paired differences are [pp, lower, upper], pointwise 95% intervals.",
        "bootstrap": {"blocks": 64, "draws": 10000, "pcg64": SEED, "seeds_averaged_within_block": True},
        "means": {a: {m: float(v.mean()) for m, v in metrics.items()} for a, metrics in data.items()},
        "paired_pp": differences, "physical_bank_costs": costs}


def finish(mode, jobs, refs, payload, rt):
    seal = DEST / "seal.json"
    if mode == "seal":
        check(not (DEST / "scores.json").exists() and not (DEST / "block_scores.json").exists(),
              "refusing reseal after scoring")
    else:
        check(mode == "score" and seal.is_file(), "seal all response tables before scoring")
    receipt, banks = inventory(jobs, refs, payload, rt)
    if mode == "seal":
        commit(seal, receipt)
        print(f"sealed {receipt['requests']} unscored requests, SHA-256 {sha(seal)}")
        return
    check(read(seal) == receipt, "sealed response table changed")
    seal_hash = sha(seal)
    blocks, report = summarize_banks(banks)
    check(sha(seal) == seal_hash, "seal changed during scoring")
    commit(DEST / "block_scores.json", {"seal_sha256": seal_hash, **blocks})
    report.update(seal_sha256=seal_hash, block_scores_sha256=sha(DEST / "block_scores.json"))
    commit(DEST / "scores.json", report)
    print(json.dumps({"scores": str(DEST / "scores.json"), "arms": {
        k: {m: round(v, 5) for m, v in report["means"][k].items() if m.endswith(".em")}
        for k in ("base", *FITTED)}}))


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "generate", "seal", "score"))
    args = parser.parse_args()
    if args.mode != "generate":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    check_frozen()
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs, refs = public_bank(), references()
        payload = plan(jobs, refs)
        rt = runtime(jobs)
        payload["tokenized_inputs_sha256"] = digest(rt.prompts)
        payload["stops"] = rt.stops
        if args.mode == "check":
            print(json.dumps(dict(status="checked", plan=digest(payload), arms=len(ARMS),
                                  blocks=64, prompts_per_arm=N, requests=N*len(ARMS),
                                  max_context=CAP+max(n for n, h in rt.prompts.values()))))
        elif args.mode == "generate":
            generate(jobs, refs, payload, rt)
        else:
            finish(args.mode, jobs, refs, payload, rt)


if __name__ == "__main__":
    main()
