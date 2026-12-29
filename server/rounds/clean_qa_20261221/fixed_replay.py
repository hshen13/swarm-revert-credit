"""Amendment 3 fixed-input diagnostic. Run in the experiment root, after
source ./environment.sh, with a GPU lease and the local frozen model:
"$python" -Bu fixed_replay.py --out results/fixed_replay.json

Fresh processes replay S-s1 updates 1 and 2. No generation, alias inference,
evaluation or writing into training directories. This tests the optimizer
conditional on saved trajectories and log likelihoods, not sampling stability.
Exit 0 exact, 3 disagreement, 1 invalid inputs or incomplete execution.
"""
import argparse
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
RUN = Path("results/clean_train/S-s1")
OUT = Path("results/fixed_replay.json")
KEEP = Path("results/diag_03/update_1")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
MANIFESTS = {
    "frozen.sha256": "e3f8738254296fb515796c10b705ae8ea4a2ffb3d973f1209ca4c5d100a98b70",
    "analysis.sha256": "718b68566637f61216797f6aab17181bf50ae4ce96053c7dfd4b5a08018f2720",
}
# Independently retained before the cold-start comparison, in
# interim_6_20261222T040638.json. These also commit to the config and artifacts.
SUMMARIES = {
    1: "8d7669847e76f0cd132ab78cd894ba9f4e2f412e7e24748448f20ca8ec7999e1",
    2: "c149903c6b028b614d132fcfe4212d808ee542083cd71725a1a651bda2f717ed",
}
CONFIG_SHA256 = "6817ee41247c338d26d14fd136861aac497ffdd8662821016306a793e32b555a"
TRAIN = ("plan/clean/train.inputs.jsonl", "plan/clean/train.labels.jsonl")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    path = Path(path)
    if not path.is_file():
        path = Path(str(path) + ".gz")
    require(path.absolute() == path.resolve(), f"unexpected input link: {path}")
    data = gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")
    with data:
        raw = data.read()
    require(sha(raw) == expected, f"SHA-256 mismatch: {path}")
    return raw


def inputs():
    """Authenticate the two training exports. Never open the pooled dataset or split."""
    pinned = {}
    for name, digest in MANIFESTS.items():
        for line in checked(name, digest).decode().splitlines():
            h, key = line.split("  ", 1)
            pinned[key] = h
    summaries = {i: json.loads(checked(RUN / f"update_{i}/summary.json", h))
                 for i, h in SUMMARIES.items()}
    require(summaries[1]["after"] == summaries[2]["before"], "reference state discontinuity")
    checked("train/verify_train.py", pinned["train/verify_train.py"])
    checked("environment.sh", pinned["environment.sh"])
    sys.path.insert(0, str(ROOT / "train"))
    import verify_train as audit
    require(Path(audit.__file__).resolve() == ROOT / "train/verify_train.py", "unexpected audit module")
    cfg = json.loads(checked(RUN / "config.json", CONFIG_SHA256))
    for s in summaries.values():
        require(audit.digest(cfg) == s["config_digest"], "wrong run configuration")
    audit.fields(cfg, arm="S", seed_index=1, seed_offset=0, base_revision=audit.REV,
                 deterministic_optimization=True, cublas_workspace=":4096:8", python_hash_seed=0,
                 split_sha256=pinned["plan/clean/split.json"], optimizer_steps_per_update=8)
    for name, h in cfg["code"].items():
        key = "code/swarm/" + name
        require(pinned[key] == h, "trainer source differs from freeze")
        checked(key, h)
    require("clean_train.py" in cfg["code"], "trainer absent from config")
    for path, h in cfg["inputs"].items():
        if path == "data/raw/musique_train.jsonl":
            require(h == pinned[path], "wrong raw source in config")
        else:
            require(path in {"plan/train_v4pp.json", "plan/smoke_v4pp.json", "plan/models.json",
                             "plan/a27_models.json", "results/adapter_a42/qwen35_9b/summary.json"},
                    "unrecognized training dependency")
            checked(path, h)
    tasks = {}
    streams = [checked(k, pinned[k]).splitlines() for k in TRAIN]
    for q, y in zip(*streams, strict=True):
        q, y = json.loads(q), json.loads(y)
        require(set(q) == {"id", "question", "evidence"} and q["id"] == y["id"]
                and q["id"] not in tasks and y["answers"], "invalid training pair")
        tasks[q["id"]] = (q, y["answers"])
    require(len(tasks) == 128 and audit.digest(list(tasks)) == cfg["ordered_train_digest"]
            and sha("\n".join(tasks).encode()) == audit.TRAIN_ORDER, "training order mismatch")
    return audit, cfg, tasks, summaries, {k: pinned[k] for k in TRAIN}


def replay_credit(c, audit, tokenizer, tasks, cfg, step, summary, folder):
    ids = c.stepslice(list(tasks), step)
    items = {k: c.Problem(k, "T1", "train", q["question"], tuple(gold), tuple(q["evidence"]),
                          supporting=(), reference=None) for k in ids for q, gold in [tasks[k]]}
    audit.fields(summary, arm="S", seed_index=1, step=step, questions=ids,
                 config_digest=audit.digest(cfg), rollouts=64)
    src = RUN / f"update_{step}"
    artifacts = {key: json.loads(checked(src / key, h)) for key, h in summary["files"].items()}
    rows = artifacts["rollout.json"]["rows"]
    c.verify_rows(rows, items, step, 0)
    # Independent implementation checks prompts, routing, scores, credit and
    # minibatches. No archived advantage is supplied to the replayed optimizer.
    prompts, calls = audit.PromptCheck(tokenizer), {}
    for row in rows:
        key, ep = row["problem"], row["episode"]
        q, gold = tasks[key]
        actions = audit.factual_calls(row)
        audit.route(actions, q, gold, ep, 0, audit.hands_for(q), row=row, prompts=prompts)
        calls.update({(ep, action): (key, call) for action, call in actions.items()})
    scores = artifacts["scores.json"]
    expected, info = audit.board_credit("S", rows, tasks, scores, summary, prompts)
    info.update(audit.optimizer(rows, artifacts["advantages.json"]["outputs"], expected, summary, ids, calls))
    info.update(retokenized=prompts.checked, calls=len(calls))

    # Reconstruct the original board queries in order and use only raw alias
    # log likelihoods, never the saved factual or counterfactual probabilities.
    queries, boards, edits, shared = c.a25.board_queries(
        tokenizer, rows, items, include_empty_factual=True, include_edits=True, card_only=False)
    raw = scores["scoring"]["log_scores"]
    require(len(queries) == len(raw), "alias query count")
    reconstructed = {
        "factual": {k: c.a25.probabilities(raw, b) for k, b in boards.items()},
        "edits": [dict(episode=k[0], wave=k[1], reader=k[2], scores=c.a25.probabilities(raw, b),
                       shared_children=sorted(shared[k])) for k, b in edits.items()],
    }
    require(c.fingerprint(reconstructed) == c.fingerprint({k: scores[k] for k in reconstructed}),
            "board scores differ")
    weights = c.a25.advantages("S", rows, items, reconstructed)
    batch = c.a19.PolicyBatch([a for group in weights.values() for a in group], len(rows))
    outputs, _ = c.a24.partition(rows, batch.actions)
    c.write_json(folder / "advantages.json", {"outputs": outputs})
    info["recomputed_sha256"] = c.digest(folder / "advantages.json")
    require(info["recomputed_sha256"] == summary["files"]["advantages.json"], "credit mismatch")
    return rows, batch, info


def compare_steps(step, summary, result):
    def stable(row):
        return {k: v for k, v in row.items() if k not in ("gpu_seconds", "wall_seconds")}

    old_ok = stable(summary["old_policy_scoring"]) == stable(result["old_policy_scoring"])
    log = []
    for i, (ref, got) in enumerate(zip(summary["optimizer_steps"], result["optimizer_steps"], strict=True), 1):
        require(all(math.isfinite(row[key]) for row in (ref, got) for key in ("gradient_norm", "loss")),
                "nonfinite optimizer trace")
        log.append(dict(step=(step - 1) * 8 + i, exact=stable(ref) == stable(got),
                        loss=got["loss"], reference_loss=ref["loss"],
                        gradient_norm=got["gradient_norm"], reference_gradient_norm=ref["gradient_norm"]))
    require(len(log) == 8, "incomplete optimizer trace")
    return dict(optimizer_steps=log, old_policy_counts_match=old_ok,
                first_different_step=next((s["step"] for s in log if not s["exact"]), None),
                **{"max_" + k + "_delta": max(abs(s[k] - s["reference_" + k]) for s in log)
                   for k in ("loss", "gradient_norm")})


def replay(c, scratch, step, report, prepared):
    import torch
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    audit, cfg, tasks, summaries, train_hashes = prepared
    summary = summaries[step]
    report.update(pid=os.getpid(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0), training_sha256=train_hashes,
                  config_digest=summary["config_digest"], source_files=summary["files"],
                  reference_before=summary["before"], reference_after=summary["after"],
                  reference_checkpoint=summary["checkpoint"])
    folder = c.ensure_scope(scratch / f"update_{step}")
    folder.mkdir()
    model = snapshot(c.BASE)
    require(model.is_dir() and model.name == cfg["base_revision"], "pinned snapshot unavailable")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rows, batch, credit = replay_credit(c, audit, tokenizer, tasks, cfg, step, summary, folder)
    report.update(credit=credit)
    previous = None
    if step == 2:
        previous = scratch / "checkpoint_1"
        first = audit.read(scratch / "round_1.json")
        require(first["after"] == summary["before"], "unexpected prior state")
        require({k: c.digest(previous / k) for k in c.checkpoint_files(1)} == first["checkpoint"],
                "temporary checkpoint changed")
    trainer = c.a19.load_trainer(c.BASE, previous)
    report["before"] = c.trainer_signature(trainer, step - 1)
    if report["before"] != summary["before"]:
        report.update(status="mismatch", reason="initialization" if step == 1 else "checkpoint reload")
        return
    if step == 1:
        c.right_parity(trainer, rows, folder)
        report["padding_bytes_match"] = c.digest(folder / "padding.json") == summary["files"]["padding.json"]
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    result = c.optimize(trainer, batch, rows, folder)
    require(c.digest(folder / "advantages.json") == credit["recomputed_sha256"], "optimizer input changed")
    c.check_steps(result["optimizer_steps"], summary["questions"])
    report.update(compare_steps(step, summary, result))
    after = c.trainer_signature(trainer, step)
    checkpoint = c.save_checkpoint(trainer, scratch / f"checkpoint_{step}", step)
    report.update(after=after, checkpoint=checkpoint,
                  weights_match=after["weights"] == summary["after"]["weights"],
                  moments_match=after["moments"] == summary["after"]["moments"],
                  checkpoint_hashes_match={k: checkpoint[k] == v for k, v in summary["checkpoint"].items()})
    exact = after == summary["after"] and report["first_different_step"] is None and report["old_policy_counts_match"]
    report.update(optimizer_exact=exact, status="exact" if exact and checkpoint == summary["checkpoint"] else "mismatch")


def write_new(path, obj):
    data = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)
    with path.open("x", encoding="utf8") as f:
        f.write(data + "\n")


def new_destination(path, allowed):
    require(path == allowed and path.resolve() == ROOT / path and not path.exists(),
            f"unsafe or existing destination: {path}")


def keep_adapter(scratch, path, rounds):
    require(len(rounds) == 2 and all(r["status"] == "exact" for r in rounds),
            "adapter retention requires both exact updates")
    new_destination(path, KEEP)
    source = scratch / "checkpoint_1"
    expected = {k: rounds[0]["reference_checkpoint"][k] for k in ADAPTER_FILES}
    for name, h in expected.items():
        checked(source / name, h)
    path.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name, h in expected.items():
        data = checked(source / name, h)
        with (path / name).open("xb") as out:
            out.write(data)
        checked(path / name, h)
    require(set(path.iterdir()) == {path / name for name in expected}, "unexpected retained file")
    return dict(path=path.as_posix(), sha256=expected)


def worker(scratch, step):
    prepared = inputs()
    sys.path.insert(0, str(ROOT / "code"))
    from swarm import clean_train as c
    require(c.ROOT == ROOT and c.ensure_scope(scratch) == scratch, "wrong experiment root")

    def run():
        report = dict(update=step, status="error")
        try:
            replay(c, scratch, step, report, prepared)
        finally:
            write_new(scratch / f"round_{step}.json", report)

    c.guarded(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-adapter", type=Path, metavar=str(KEEP),
                        help="On full success, preserve only update 1 adapter files in this fresh directory.")
    args = parser.parse_args()
    require(__debug__ and Path.cwd() == ROOT and ROOT.name == "clean_qa_20261221", "wrong root or -O")
    new_destination(args.out, OUT)
    if args.keep_adapter:
        new_destination(args.keep_adapter, KEEP)
    import fcntl
    with Path(__file__).open("rb") as lock, tempfile.TemporaryDirectory(prefix=".fixed_", dir=ROOT / "results") as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not OUT.exists(), "report already exists")
        scratch = Path(tmp)
        os.environ.update(PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_USE_V2_MODEL_RUNNER="0",
                          OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        rounds = []
        for step in (1, 2):
            child = multiprocessing.get_context("spawn").Process(target=worker, args=(scratch, step))
            child.start()
            try:
                child.join()
            finally:
                if child.is_alive():
                    child.terminate()
                    child.join()
            path = scratch / f"round_{step}.json"
            entry = json.loads(path.read_bytes()) if path.exists() else dict(update=step, status="error")
            entry["exitcode"] = child.exitcode
            if child.exitcode != 0:
                entry["status"] = "error"
            rounds.append(entry)
            print("fixed replay", step, entry["status"], flush=True)
            if entry["status"] == "error" or entry.get("after") != entry.get("reference_after"):
                break
        exact = len(rounds) == 2 and all(e["status"] == "exact" for e in rounds)
        error = any(e["status"] == "error" for e in rounds)
        status = "error" if error else "exact" if exact else "mismatch"
        saved = keep_adapter(scratch, args.keep_adapter, rounds) if exact and args.keep_adapter else None
        write_new(OUT, dict(status=status, run="S-s1", manifests=MANIFESTS, summary_sha256=SUMMARIES,
                            config_sha256=CONFIG_SHA256, retained_adapter=saved,
                            script_sha256=sha(Path(__file__).read_bytes()), rounds=rounds,
                            fixed_input_optimizer_exact=len(rounds) == 2 and not error and
                            all(e.get("optimizer_exact", False) for e in rounds),
                            scope="Loss and preclip norm per step. Named weights and Adam state at update "
                                  "boundaries. No generation or new alias scores. Timings excluded."))
        return 1 if error else 0 if exact else 3


if __name__ == "__main__":
    sys.exit(main())
