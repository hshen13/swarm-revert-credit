"""CPU-only development gate. Open references only after verified, frozen generation.
Exit 0 = eligible, 2 = ineligible; a malformed or missing artifact raises an error.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import string
from tempfile import NamedTemporaryFile

PINS = {
    "musique": "7de2d9998d8f8fbd2f0c8c04b6161e7063e5c8b65432fdaf94c6273cfd1f1b8e",
    "hotpot": "3aba88005f2966eb444ad2966f1e8ee9777240c01f96daabfb4a81dd121bbbdd",
    "wiki": "6d4f5e812604011ff56e8f791845d99fae87a5a65da34b3ae8af0fd6f146f018",
}

ROUNDS = Path("/workspace/arr_swarm/rounds")
HOT = Path("/workspace/.hf_home/hub/datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor")
WIKI = Path("/dev/shm/arr_swarm_cross35/fit36/train.parquet")
REVISIONS = {"qwen": "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "mini": "42433e90dad95123ab87729fd7011e7110629556"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def checksum(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def data(path, signature=None, lines=False):
    b = path.read_bytes()
    check(signature is None or sha256(b).hexdigest() == signature, "digest mismatch: " + str(path))
    return [json.loads(x) for x in b.splitlines()] if lines else json.loads(b)


def commit(path, report):
    b = (json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(path.read_bytes() == b, "existing receipt differs, keep both attempts separately")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    tmp = Path(f.name)
    try:
        if os.name == "nt":
            os.rename(tmp, path)  # Windows raises FileExistsError on a race.
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def parse(text):
    text = text.strip()
    if not re.fullmatch(r"ANSWER:[ \t]*\S[^\r\n]*", text, flags=re.I):
        return None
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text.rsplit("</think>", 1)[-1], flags=re.S)
    m = re.findall(r"(?im)^[ \t]*(?:\*\*)?(?:final )?answer[ \t]*:(?:\*\*)?[ \t]*(.+)$", text)
    return (m[-1].strip().strip("*").strip() or None) if m else None


def score(answer, aliases):
    if answer is None:
        return 0, 0.
    p, gold = normalize(answer), set(map(normalize, aliases))
    def f1(g):
        if not p or not g or {p, g} & {"yes", "no", "no answer"}:
            return float(p == g)
        overlap = sum((Counter(p.split()) & Counter(g.split())).values())
        return 2 * overlap / (len(p.split()) + len(g.split()))
    return int(p in gold), max(map(f1, gold))


def references(args, plan, receipt, keys):
    if args.dataset == "musique":
        sig = receipt["files_sha256"]["dev.labels.jsonl"]
        raw = data(plan / "dev.labels.jsonl", sig, lines=True)
        check([r["id"] for r in raw] == keys, "MuSiQue dev order")
        return [r["answers"] for r in raw], [sig]

    import pyarrow.parquet as pq
    hotpot = args.dataset == "hotpot"
    paths = ([args.hotpot / f"train-0000{i}-of-00002.parquet" for i in (0,1)]
             if hotpot else [args.wiki])
    signature = receipt["raw_sha256"]
    check(len(receipt["rows"]) == 178 and len(paths) == len(signature), "unexpected source inventory")
    for p, sig in zip(paths, signature, strict=True):
        check(checksum(p) == sig, f"raw training source mismatch: {p}")
    uid = "id" if hotpot else "_id"
    tables = [pq.read_table(p, columns=[uid, "answer", "type"]) for p in paths]
    gold = []
    for key, (j, i, kind) in zip(keys, receipt["rows"][128:], strict=True):
        row = tables[j].slice(i, 1).to_pylist()[0]
        check(args.dataset + ":" + row[uid] == key and row["type"] == kind,
              "source row mismatch, refusing to realign")
        gold.append([row["answer"]])
    return gold, signature


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def fields(record, **required):
    for k, v in required.items():
        check(record[k] == v, "unexpected field " + k)


def validate(args, inputs_hash, keys):
    path = args.predictions
    checked = data(path / "receipt.json")
    check(checked["passed"] is True, "no successful replay")
    frozen = data(path / "blind.json", checked["blind_sha256"])
    check(checked["plan"] == frozen["plan"] and checked["stats"] == frozen["stats"],
          "receipt or plan mismatch")
    rev = REVISIONS[args.model]
    fields(checked["plan"], role="dev", dataset=args.dataset, model=args.model,
           revision=rev, inputs_sha256=inputs_hash, labels_read=False, adapter=False, seed=20261126,
           temperature=.7, thinking=False, width=16, n=50, reader_cap=32, answerer_cap=16,
           max_num_seqs=64, max_num_batched_tokens=16384)
    fields(frozen["stack"], model_revision=rev, tokenizer_revision=rev, seed=20261126,
           framework="vllm", vllm="0.30.0+cu129", max_num_seqs=64, max_num_batched_tokens=16384,
           scheduler_verified=True, enforce_eager=False, async_scheduling=False, dtype="bfloat16",
           max_model_len=40960, enable_lora=True, enable_prefix_caching=True, batch_invariant=False)
    rows, all_calls, stats = frozen["rows"], frozen["calls"], frozen["stats"]
    check([x["problem"] for x in rows] == keys and len(set(keys)) == len(keys) == 50,
          "questions missing, reordered, or duplicated")
    fields(stats, n=50, row_hash=digest(rows))
    check(stats["submissions"][0] == 800 and len(all_calls) == sum(stats["submissions"]),
          "missing submissions")
    by_question = defaultdict(dict)
    counters = Counter()
    for c in all_calls:
        k, a = c["problem"], c["action"]
        m = re.fullmatch(r"wave:(\d+):(answerer|reader:\d+)", a)
        check(k in keys and m and a not in by_question[k], "unexpected call")
        role = a.split(":")[2]
        cap = 32 if role == "reader" else 16
        fields(c, cap=cap, thinking=False, adapter=False, temperature=.7, episode=f"I8:A1:16:{k}:0")
        check(c["finish"] in ("stop", "length") and
              0 < c["completion_tokens"] == len(c["completion_ids"]) <= cap and
              (c["finish"] != "length" or c["completion_tokens"] == cap), "generation failed")
        by_question[k][a] = c
        counters[role] += 1
        counters[role + "_prompt_tokens"] += c["prompt_tokens"]
        counters[role + "_generated_tokens"] += c["completion_tokens"]
        counters[role + "_cut"] += int(c["finish"] == "length")
    check(dict(counters) == stats["requests"], "wrong call counts")
    final, predictions, inventory = [], [], []
    for i, (row, k) in enumerate(zip(rows, keys, strict=True)):
        calls = by_question[k]
        check(row["em"] is None and row["f1"] is None, "non-blind row")
        waves = row["waves"]
        last = waves[-1]
        answerer = calls[f"wave:{last['wave']}:answerer"]
        check(answerer["text"] == last["answerer"]["text"], "wrong final answer")
        pred = parse(answerer["text"])
        fields(row, answer=pred, parsable=pred is not None)
        used = set()
        for n, w in enumerate(waves, 1):
            check(n == w["wave"], "missing wave")
            names = [f"wave:{n}:reader:{a['reader']}" for a in w["readers"]]
            if w["answerer"] is not None:
                names.append(f"wave:{n}:answerer")
            used.update(names)
        check(used == set(calls), "missing/extra call within wave")
        final.append(answerer)
        predictions.append(pred)
        inventory.append(dict(item=i, calls=len(calls), cut_calls=sum(c["finish"] == "length" for c in calls.values()),
                              final_cut=answerer["finish"] == "length", parsable=pred is not None,
                              posted=len(last["board"])))
    fields(stats, parsable=sum(x["parsable"] for x in inventory),
           posted=sum(x["posted"] for x in inventory), nonempty=sum(x["posted"] > 0 for x in inventory))
    groups = {"all": all_calls, "final": final}
    groups.update({r: [c for c in all_calls if c["action"].split(":")[2] == r]
                   for r in ("reader", "answerer")})
    return checked, inventory, predictions, groups


def rates(calls):
    n = len(calls)
    cut = sum(c["finish"] == "length" for c in calls)
    return dict(n=n, cut=cut, cut_rate=cut / n, ended_at_cap=sum(c["completion_tokens"] == c["cap"] for c in calls),
                prompt_tokens=sum(c["prompt_tokens"] for c in calls),
                completion_tokens=sum(c["completion_tokens"] for c in calls))


def assess(inventory, predictions, gold, groups):
    check(len(inventory) == len(groups["final"]) == 50, "unexpected number of dev items")
    for item, pred, refs in zip(inventory, predictions, gold, strict=True):
        check(isinstance(refs, list) and refs and all(isinstance(a, str) for a in refs), "missing reference")
        item["em"], item["f1"] = score(pred, refs)
    n = len(inventory)
    correct = sum(x["em"] for x in inventory)
    truncation = {name: rates(calls) for name, calls in groups.items()}
    reasons = []
    if not n <= 5*correct <= 4*n:
        reasons.append("EM outside [0.20, 0.80]")
    for name in ("all", "final"):
        if 20 * truncation[name]["cut"] >= truncation[name]["n"]:
            reasons.append(name + " truncation >= 0.05")
    failures = sum(not x["parsable"] for x in inventory)
    return dict(passed=not reasons, reasons=reasons, primary="em", n=n, correct=correct, em=correct / n,
                f1=sum(x["f1"] for x in inventory) / n, unparsable=failures, unparsable_rate=failures/n,
                any_cut_questions=sum(x["cut_calls"] > 0 for x in inventory),
                truncation=truncation, observations=inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PINS, required=True)
    parser.add_argument("--model", choices=REVISIONS, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="directory with blind.json and receipt.json")
    parser.add_argument("--out", type=Path, required=True, help="new development score JSON file")
    parser.add_argument("--inputs", type=Path, help="directory containing original dev.inputs.jsonl")
    parser.add_argument("--hotpot", type=Path, default=HOT)
    parser.add_argument("--wiki", type=Path, default=WIKI)
    args = parser.parse_args()
    ds = args.dataset
    check(args.model == "qwen" or ds == "musique", "Mini is restricted to MuSiQue")
    src = ROUNDS / ("clean_qa_20261221" if ds == "musique" else f"cross35/qa36/stratified/{ds}")
    plan = args.inputs or src / "plan/clean"
    if plan.name == "dev.inputs.jsonl":
        plan = plan.parent
    check(plan.resolve() not in args.out.resolve().parents, "never write in the data directory")
    receipt = data(plan / "split_audit.json", PINS[ds])
    hashes = receipt["files_sha256"]
    split = data(plan / "split.json", hashes["split.json"])
    keys = split["dev"]
    check(len(split["train"]) == 128 and len(split["held"]) == 300 and
          len(set(keys + split["train"] + split["held"])) == 478, "split leakage or wrong sizes")
    inputs = data(plan / "dev.inputs.jsonl", hashes["dev.inputs.jsonl"], lines=True)
    check([x["id"] for x in inputs] == keys and all(set(x) == {"id","question","evidence"} for x in inputs),
          "input alignment")
    checked, inventory, predictions, groups = validate(args, hashes["dev.inputs.jsonl"], keys)
    gold, sources = references(args, plan, receipt, keys)
    report = assess(inventory, predictions, gold, groups)
    report.update(schema=1, dataset=ds, model=args.model, revision=REVISIONS[args.model],
                  inputs_sha256=hashes["dev.inputs.jsonl"], split_audit_sha256=PINS[ds],
                  source_sha256=sources, blind_sha256=checked["blind_sha256"],
                  receipt_sha256=checksum(args.predictions / "receipt.json"),
                  scorer_sha256=checksum(Path(__file__)), plan_sha256=digest(checked["plan"]))
    check(checksum(args.predictions / "blind.json") == checked["blind_sha256"] and
          data(args.predictions / "receipt.json") == checked, "generation changed during scoring")
    commit(args.out, report)
    print(json.dumps({k:v for k,v in report.items() if k != "observations"}, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
