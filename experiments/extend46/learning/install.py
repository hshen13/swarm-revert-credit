"""Install pinned, isolated training workers with the original driver and independent audit."""
import argparse
import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parent
PINS = {
    "musique": "7de2d9998d8f8fbd2f0c8c04b6161e7063e5c8b65432fdaf94c6273cfd1f1b8e",
    "hotpot": "3aba88005f2966eb444ad2966f1e8ee9777240c01f96daabfb4a81dd121bbbdd",
    "wiki": "6d4f5e812604011ff56e8f791845d99fae87a5a65da34b3ae8af0fd6f146f018",
}
OVERLAP = "c6147f41ffd725cfdb06b2f5d89bbeda24cba77252bebf4902d5ed26b6ad6cd4"
ORIGINAL = {
    "clean_train.py": "6020cc7f338f9f3b824f695254dd4c9237b63da45a038dd28191db368405b805",
    "ours_a25_train.py": "4adb0d31cbc322d838488e7882944ea25820a9216b99b4b5c2758e51a26650ce",
    "verify_train.py": "40327cbf4ade77352849aa3e6eb4bb9830db2decbab43dc0d06373f123550f47",
    "ours_v4.py": "95befb409ad439268cf807fc0006618903796d1b00117151fbc1e9d2cd716acc",
    "ours_a21_response.py": "5875a96191303e49c796b0d01444a90ffda950295817162075153f941051be1c",
    "ours_a21.py": "d37712aa17c6053accb1dd264ed5bfb450d5f3e326829da3aec11c3ca3dab448",
    "ours_a22.py": "498763995c075123ef95615500da1a36f00b5aa7789a62db4125fd20dc528cbc",
    "ours_v4_credit.py": "bbded936d2cbe712fc81369477a3361da8a29d01104b23721dc3f1cf905fb334",
    "scoring.py": "41f7c2a9f64e6a515dbf05d4fde6cf4c6362a3fe4f7a68653cfef8137cf20031",
    "ours_a13_relay.py": "3ba66ebb4acdfb0bdb531ee3afc5ecf2e744e8174922c49b12d4d1e3e56d7f46",
    "ours_a24.py": "5421d7a850c539867c4ad59586e8668379eb6c24d29197e359cac77ac530240b",
    "engine.py": "e562683377d0c85132a2a1748f48ea98025e55f13f043e522be963dcc94bf825",
    "smoke.py": "6c17986309bbba41ffe2dd62c6783a6725991b2a126e98600a669ed7f5840490",
    "ours_a12.py": "6c48edae8e0702755a31fe5becc15052789e14c26fe647af9f1b99d1596137a7",
    "alias_scoring.py": "733c1fc28c08d58263fd40ce5f85810e43ce39cd100b2e9ea01eb45dfc6e06d4",
}
CORE = ("F-GS", "F-GP", "F-CS", "S", "R0", "RD")
NEW = ("R0", "RD", "MATCH", "SHUFFLE")
FULL = CORE + ("MATCH", "SHUFFLE")
OLD = 'ARMS = ("S", "F-CS", "F-GS", "BL-SHARP", "BL-CCPO", "BL-LEAD-8")'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def consume(p, signature=None):
    data = p.read_bytes()
    check(not signature or digest(data) == signature, f"wrong source {p} {digest(data)}")
    return data


def change(s, old, new):
    check(s.count(old) == 1, f"expected one match for {old!r}")
    return s.replace(old, new)


def replace(s, start, end, new):
    left = s.index(start)
    right = s.index(end, left)
    return s[:left] + new + s[right:]


def compiled_stack(originals, trainer, verify):
    """Train and score with one serving contract. Do not fall back to another backend."""
    t = change(trainer, 'a19.resident_engine(BASE, training=True,',
               'a19.resident_engine(BASE, training=True, max_num_seqs=64,')
    g = originals["engine.py"].decode()
    g = change(g, '''        if enforce_eager:
            options["enforce_eager"] = True''',
               '''        if enforce_eager or options["max_num_seqs"] != 64 or options["max_num_batched_tokens"] != 16384:
            raise ValueError("unqualified serving configuration")''')
    g = change(g, '        if logprobs_mode is not None or block_size is not None:',
               '''        actual = self.llm.llm_engine.vllm_config
        sched = actual.scheduler_config
        if (actual.model_config.enforce_eager or sched.max_num_seqs != 64 or
                sched.max_num_batched_tokens != 16384):
            self.close()
            raise RuntimeError("effective serving configuration differs from request")
        self.stack.update(enforce_eager=False, scheduler_verified=True)
        if logprobs_mode is not None or block_size is not None:''')
    alias = originals["alias_scoring.py"].decode()
    alias = replace(alias, 'from .ours_a17 import alias_request_batches', 'from .ours_v3 import read', '')
    alias = replace(alias, '    def calls():', 'def summarize(calls):', '''    # All aliases enter one concurrent submission. vLLM schedules its own microbatches.
    fields = (*TOKEN_FIELDS, "gpu_seconds", "wall_seconds", "prompt_suffix_log_likelihood")
    calls = iter(engine.generate(list(requests())))
    result = [[{k: call[k] for k in fields} for call in (next(calls) for _ in aliases)] for aliases in boards]
    if next(calls, None) is not None:
        raise RuntimeError("extra alias result")
    return result


def worker(base, adapter, inputs, reference, output, resume_batches=False, split_batch=None, split_parts=2,
           memory=0.45, split_reference=False):
    if split_batch is not None or split_reference:
        raise ValueError("split submissions disabled")
    boards = read(inputs)
    engine = qualified_engine(base, prefix_cache=False, max_context=40960, memory=memory,
                              enable_lora=True, adapter_path=str(adapter) if adapter else None,
                              max_num_seqs=64, async_scheduling=False, logprobs_mode="raw_logprobs")
    try:
        write_json(output, {"calls": score_in_engine(engine, boards, 0),
                            "inference_stack": engine.stack, "load_seconds": engine.load_seconds})
    finally:
        engine.close()


''')
    alias = replace(alias, '    """Use training-side scores', 'def main():', '''    """All arms require the same alias backend. Never switch on a CUDA error."""
    started = monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        scratch = Path(tmp)
        inputs, reference, output = (scratch / name for name in ("inputs.json", "reference.json", "scores.json"))
        write_json(inputs, boards)
        command = [executable, "-u", "-m", "swarm.alias_scoring", "--memory", str(memory),
                   base, str(adapter or ""), str(inputs), str(reference), str(output)]
        run(command, check=True)
        result = read(output)
    elapsed = monotonic() - started
    return {"log_scores": log_scores(result["calls"]), "score_paths": ["compiled_vllm"] * len(boards),
            **summarize(result["calls"]), "gpu_seconds": elapsed, "wall_seconds": elapsed,
            "load_seconds": result["load_seconds"], "scorer_stack": result["inference_stack"],
            "compiled_vllm_calls": result["calls"], "crosscheck": None}


''')
    v = replace(verify, '    if paths[0] == "eager_vllm":', '    fields(data["scorer_stack"],',
                '''    check(paths[0] == "compiled_vllm" and data["crosscheck"] is None, "unexpected alias backend")
    same([[c["prompt_suffix_log_likelihood"] for c in group] for group in data["compiled_vllm_calls"]],
         logps, "changed alias likelihood")
    fields(data["scorer_stack"], framework="vllm", vllm="0.30.0+cu129", dtype="bfloat16", seed=SEED,
           enable_lora=True, logprobs_mode="raw_logprobs", max_model_len=40960, max_num_seqs=64,
           max_num_batched_tokens=16384, enforce_eager=False, scheduler_verified=True)
''')
    v = v.replace("eager_vllm", "compiled_vllm")
    v = change(v, '    stack = rollout["inference_stack"]',
               '''    stack = rollout["inference_stack"]
    fields(stack, framework="vllm", vllm="0.30.0+cu129", max_num_seqs=64,
           max_num_batched_tokens=16384, enable_prefix_caching=True,
           enforce_eager=False, scheduler_verified=True)''')
    return t, v, g, alias


def modify(ds, arms, originals, manifest, seeds=3):
    check(digest(manifest) == PINS[ds], "split receipt changed")
    for f, h in ORIGINAL.items():
        check(digest(originals[f]) == h, f"source changed: {f}")
    info = json.loads(manifest)
    hashes = info["files_sha256"]
    target = ds != "musique"
    check(arms in ((CORE,) if target else (NEW, FULL)), "invalid design")
    check(seeds == 3 or (not target and seeds == 5), "invalid seed schedule")
    registry = "ARMS = " + json.dumps(list(arms)).replace("[", "(").replace("]", ")")
    t = change(originals["clean_train.py"].decode(), OLD, registry)
    t = change(t, "Clean MuSiQue experiment", f"Learning 46 {ds} experiment")
    t = change(t, "from . import ours_a25_train as a25", "from . import learning46 as a25")
    t = change(t, 'RAW = ROOT / "data/raw/musique_train.jsonl"',
               'RAW = ROOT / "plan/clean/train.inputs.jsonl"\nLAB = ROOT / "plan/clean/train.labels.jsonl"')
    t = change(t, 'k.startswith("musique:")', f'k.startswith("{ds}:")')
    t = replace(t, '    selected, found = set(ids)', '    require(set(found) == selected', '''    selected, found = set(ids), {}
    with path.open(encoding="utf8") as inp, LAB.open(encoding="utf8") as labels:
        for k, line, label in zip(ids, inp, labels, strict=True):
            q, g = json.loads(line), json.loads(label)
            require(set(q) == {"id", "question", "evidence"} and k == q["id"] == g["id"]
                    and k not in found, "Training key mismatch")
            aliases = tuple(g["answers"])
            require(aliases and len(aliases) == len(set(aliases)) and
                    all(isinstance(a, str) for a in aliases), "Invalid aliases")
            problem = Problem(k, "T1", "train", q["question"], aliases, tuple(q["evidence"]),
                              supporting=(), reference=None)
            require(not problem.policy_input().supporting, "Support hints forbidden")
            found[k] = problem
''')
    t = change(t, 'ADAPTER_TEST, RAW]', 'ADAPTER_TEST, RAW, LAB]')
    t = change(t, '    train = split_keys(read(split_path))', f'''    require(digest(split_path) == "{hashes['split.json']}" and
            digest(RAW) == "{hashes['train.inputs.jsonl']}" and
            digest(LAB) == "{hashes['train.labels.jsonl']}", "Frozen split changed")
    train = split_keys(read(split_path))''')
    v = change(originals["verify_train.py"].decode(), OLD, registry)
    if target:
        v = change(v, '921212c8d059671acf78cfa71b2c8830dff61dee8194d8eef2b3bafcef22c6a2', info["order"])
        v = replace(v, '    for values in audit["checks"]', '    inputs, labels = PLAN', f'''    overlap = read(PLAN / "overlap.json", "{OVERLAP}")
    check(overlap["checks"] == len(overlap["tests"]) == 26 and
          not any(any(t.values()) for t in overlap["tests"].values()), "cross-corpus overlap")
''')
    v = change(v, '    audit = read(PLAN / "split_audit.json")',
               f'    audit = read(PLAN / "split_audit.json", "{PINS[ds]}")')
    v = change(v, '"data/raw/musique_train.jsonl"', '"plan/clean/train.inputs.jsonl", "plan/clean/train.labels.jsonl"')
    v = replace(v, '    check(inputs_sha[files[-1]]', '    check(read(Path(files[-2]))', '')
    v = change(v, 'read(Path(files[-2]))', 'read(Path(files[-3]))')
    v = change(v, '    fields(summary["credit"], reader_score="s_sync", answerer_score="s_sync",',
               '''    rule = "s_sync_except_binary" if BINARY46 else "s_sync"
    fields(summary["credit"], reader_score="match" if arm == "MATCH" else rule,
           answerer_score=rule, reader_credit=arm, gpu_seconds=data["gpu_seconds"],''')
    v = change(v, '    def probability(board):', '    def probability(q, groups, board):')
    v = replace(v, '    expected, factual, removals = {}, {}, {}', 'def normalize(values):',
                '''    expected, report = credit46(arm, rows, tasks, scores, prompts, probability)
    check(index == len(logps), "unexpected score query")
    report.update(boards=index, path=paths[0])
    return expected, report


''')
    audit = change((D / "audit46.py").read_text(encoding="utf8"), "BINARY46 = False", f"BINARY46 = {target}")
    v = change(v, "def board_credit(", audit + "\n\ndef board_credit(")
    n, runs = len(arms), len(arms)*seeds
    schedule = str(tuple(range(1, seeds + 1)))
    t = change(t, 'choices=(1, 2, 3)', 'choices=' + schedule)
    v = change(v, 'for seed in (1, 2, 3):', f'for seed in {schedule}:')
    for old, new in [('== 18:', f'== {runs}:'), ('expected_runs=18', f'expected_runs={runs}'),
                     ('complete_runs"] < 18', f'complete_runs"] < {runs}'),
                     ('(144, 1152, 9216, 45)', str((8*runs, 64*runs, 512*runs, seeds*n*(n-1)//2)))]:
        v = change(v, old, new)
    l = change((D / "learning46.py").read_text(encoding="utf8"), "BINARY = False", f"BINARY = {target}")
    mods = {"code/swarm/clean_train.py": t, "code/swarm/learning46.py": l, "train/verify_train.py": v}
    t, v, g, alias = compiled_stack(originals, t, v)
    mods.update({"code/swarm/clean_train.py": t, "train/verify_train.py": v,
                 "code/swarm/engine.py": g, "code/swarm/alias_scoring.py": alias})
    for name, source in mods.items():
        compile(source, name, "exec")
    return {k: x.encode() for k, x in mods.items()}


def prepare(ds, src, stratified, full, seeds):
    src = src.resolve()
    check(not full or ds == "musique", "--full-arms is MuSiQue only")
    plan = (src if ds == "musique" else stratified / ds) / "plan/clean"
    arms = (FULL if full else NEW) if ds == "musique" else CORE
    manifest = consume(plan / "split_audit.json", PINS[ds])
    inputs = {p.name: consume(p) for p in (src / "code/swarm").glob("*.py")}
    inputs["verify_train.py"] = consume(src / "train/verify_train.py")
    files = {f"code/swarm/{p}": data for p, data in inputs.items()
             if p not in ("clean_train.py", "verify_train.py", "learning46.py")}
    files.update(modify(ds, arms, inputs, manifest, seeds))
    # matharena_score imports fcg_runner even on QA-only runs. Some historical
    # installations already provide this dependency externally on PYTHONPATH.
    for p in (src / "code/fcg_runner").glob("*.py"):
        files[p.relative_to(src).as_posix()] = consume(p)
    for name in ["plan/models.json", "plan/a27_models.json", "plan/train_v4pp.json", "plan/smoke_v4pp.json",
                 "results/adapter_a42/qwen35_9b/summary.json"]:
        files[name] = consume(src / name)
    for p in (src / "plan/rubrics").glob("*.json"):
        files[p.relative_to(src).as_posix()] = consume(p)
    files["plan/clean/split_audit.json"] = manifest
    if ds != "musique":
        files["plan/clean/overlap.json"] = consume(stratified / "overlap.json", OVERLAP)
    for name in ("split.json", "train.inputs.jsonl", "train.labels.jsonl"):
        files["plan/clean/" + name] = consume(plan / name, json.loads(manifest)["files_sha256"][name])
    return files, arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=PINS)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stratified", type=Path)
    parser.add_argument("--full-arms", action="store_true")
    parser.add_argument("--seeds", type=int, choices=(3, 5), default=3)
    args = parser.parse_args()
    target = args.out
    check(__debug__, "use unoptimized Python")
    check(args.dataset == "musique" or args.stratified, "--stratified required")
    check(target.is_absolute() and target.resolve() == target and
          args.source.resolve() not in (target, *target.parents), "expected a separate absolute directory")
    check(not target.exists() or not any(target.iterdir()), "new empty directory required")
    files, arms = prepare(args.dataset, args.source, args.stratified, args.full_arms, args.seeds)
    files["runtime.sha256"] = "".join(
        f"{digest(files[k])}  {k}\n" for k in sorted(files)).encode()
    for name, data in files.items():
        p = target / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            f.write(data)
    print(json.dumps(dict(dataset=args.dataset, arms=arms, seeds=args.seeds, path=str(target),
                          files=len(files)-1, runtime_sha256=digest(files["runtime.sha256"]))))


if __name__ == "__main__":
    main()
