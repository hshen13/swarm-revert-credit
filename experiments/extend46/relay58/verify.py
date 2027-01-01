"""Second, CPU-only verification of a complete ordered activation journal.

The caller must authenticate the independent preflight, journal and code pins.
No model, corpus or live stack is opened. Cache totals cannot prove a reset,
and matching slot metadata alone cannot establish numerical activation.
"""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import re


def check(ok, message):
    if not ok:
        raise ValueError(message)


def _load(relative, pin):
    path = Path(__file__).resolve().parents[1] / relative
    check(sha256(path.read_bytes()).hexdigest() == pin, "qualification code drift")
    spec = spec_from_file_location("_audit58_" + path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


IDENTITY = "ac9f85e16f8b220517b0161d8ab915e3ca94c643685c819909cc34b7347bb010"
activation = _load("relay55/activation.py",
                   "89075dde17c13a53d9d9624cd0bc1b08ff0675a637503e9f5c2cb9806660954d")
ident = _load("relay54/identity54.py", IDENTITY)
MANIFEST = "1008b626054d619f34870a3e5a77a0753d3ae46ef03ff10ab82add2fa6df307b"
POLICY = "ef620912c2619f923ca812a436efdd805b37189e0aba336ec38e442e580664bd"
MODES = ("off", "on", "mix", "inverse", "readers")
SERVE = (*MODES, *(name + "_repeat" for name in MODES))
HF = ("hf_off", "hf_on")
digest = activation.digest


def _sha(x):
    return type(x) is str and re.fullmatch("[a-f0-9]{64}", x)


def _duration(x):
    check(type(x) in (float, int) and math.isfinite(x) and x >= 0, "invalid elapsed time")


def _identity(profile, live, hf):
    check(type(profile) is dict and type(live) is dict and live.get("scripted") is False
          and set(live) == set(profile) | {"scripted", "inference_stack"}
          and not {"scripted", "inference_stack"}.intersection(profile)
          and digest({k: live[k] for k in profile}) == digest(profile), "preflight mismatch")
    check(type(live["inference_stack"]) is dict, "missing stack")
    ident.stack_check(live["inference_stack"], "qwen")
    key, repo, revision, stops = ident.MODELS["qwen"]
    fixed = dict(schema=1, model="qwen", base=key, repo=repo, model_revision=revision,
                 dataset="wiki", mode="reader", caps=[32, 16], train_answerer=False,
                 runtime_sha256=ident.RUNTIMES["qwen", "wiki"], identity_sha256=IDENTITY,
                 tokenizer_sha256=ident.FILES["qwen"]["tokenizer.json"],
                 model_files_sha256=digest(ident.FILES["qwen"]))
    check(set(profile) == set(fixed) | {"tokenizer", "adapter", "adapter_sha256",
          "source_adapter_sha256", "run"} and digest({k: profile[k] for k in fixed}) == digest(fixed),
          "wrong preflight profile")
    tok = profile["tokenizer"]
    check(type(tok) is dict and set(tok) == {"tokenizer_class", "backend_sha256",
          "chat_template_sha256", "probe_sha256", "bos", "eos", "pad", "stops"}
          and tok["stops"] == stops and type(tok["tokenizer_class"]) is str and tok["tokenizer_class"]
          and all(_sha(tok[k]) for k in tok if k.endswith("_sha256")), "invalid tokenizer proof")
    a = profile["adapter"]
    check(type(a) is dict and set(a) == {"source", "export", "receipt_sha256", "adapter_id", "proof"}
          and type(a["adapter_id"]) is int and a["adapter_id"] > 0, "adapter inventory")
    run = profile["run"]
    check(type(run) is str and re.fullmatch(r"(?:F-CS|F-GS|F-GP|S|R0|RD)-s[1-3]", run)
          and _sha(a["receipt_sha256"]) and
          ident.RECEIPTS.get(("wiki", run), a["receipt_sha256"]) == a["receipt_sha256"],
          "checkpoint receipt mismatch")
    proof = a["proof"]
    check(type(proof) is dict and set(proof) == {"tensors", "tensor_map_sha256",
          "prefix", "serving_prefix"} and type(proof["tensors"]) is int and proof["tensors"] == 256
          and _sha(proof["tensor_map_sha256"]) and proof["prefix"] == "base_model.model.model.layers."
          and proof["serving_prefix"] == "base_model.model.model.language_model.layers.",
          "invalid tensor mapping proof")
    for side, field in (("source", "source_adapter_sha256"), ("export", "adapter_sha256")):
        ck = a[side]
        check(type(ck) is dict and set(ck) == {ident.CONFIG, ident.WEIGHT}
              and all(_sha(h) for h in ck.values()) and ck[ident.WEIGHT] == profile[field],
              "checkpoint hash mismatch")
    check(a["source"][ident.CONFIG] == a["export"][ident.CONFIG], "changed adapter settings")
    expected = dict(run=run, receipt_sha256=a["receipt_sha256"],
                    source_adapter_sha256=profile["source_adapter_sha256"],
                    runtime_sha256=fixed["runtime_sha256"], model_revision=revision,
                    manifest_sha256=MANIFEST, policy_sha256=POLICY)
    check(type(hf) is dict and set(hf) == set(expected) | {"runs", "wall_seconds"}
          and all(hf[k] == v for k, v in expected.items())
          and type(hf["runs"]) is dict and tuple(hf["runs"]) == HF, "unpaired HF reference")
    _duration(hf["wall_seconds"])


def _manifest(manifest):
    check(activation.RUNS == (*HF, *SERVE) and digest(activation.policy()) == POLICY,
          "thresholds or route order changed")
    activation.validate_manifest(manifest, MANIFEST)
    check(len({x["prompt_sha256"] for x in manifest}) == 64
          and Counter(x["role"] for x in manifest) == {"source": 24, "other": 24, "answerer": 16},
          "incorrect coverage")
    for i, x in enumerate(manifest):
        s, j = divmod(i, 8)
        slot = (s, (s+4)%8, s+8, s+8, (s+1)%8, None, 8+(s+2)%8, None)[j]
        check(x["request_id"] == f"s55-{i:02d}" and x["source_slots"] == [s, s+8]
              and x["slot"] == slot and 1 < x["completion_tokens"] <= (16 if slot is None else 32),
              "prescribed probe order or lengths changed")


def _active(name, x):
    slot = x["slot"]
    src = slot in x["source_slots"]
    return {"hf_on": True, "hf_off": False, "off": False, "on": True, "mix": src,
            "inverse": slot is not None and not src, "readers": slot is not None}[
                name.removesuffix("_repeat")]


def _budget(b, m, n_on):
    steps = [x["completion_tokens"] for x in m]
    first = sum(x["prompt_tokens"] for x in m)
    prompt = sum(x["prompt_tokens"]*n + n*(n-1)//2 for x, n in zip(m, steps, strict=True))
    expected = dict(requests=sum(steps), decoded=sum(steps), waves=max(steps),
                    adapted=n_on, prompt=prompt)
    check(type(b) is dict and set(b) == set(expected) | {"cached", "initial_cached", "elapsed_wall_seconds"}
          and all(type(b[k]) is int for k in b if k != "elapsed_wall_seconds")
          and all(b[k] == v for k, v in expected.items()), "step or routing budget mismatch")
    check(0 <= b["initial_cached"] <= first
          and 0 <= b["cached"] - b["initial_cached"] <= prompt - first,
          "impossible first-step or subsequent cache accounting")
    _duration(b["elapsed_wall_seconds"])


def _slots(s, adapted):
    if not adapted:
        check(s is None, "unexpected worker query while off")
        return
    check(type(s) is dict and set(s) == {"architecture", "nonzero_modules", "modules",
          "available_modules", "adapter_in_slot"} and s["adapter_in_slot"] is True
          and type(s["architecture"]) is str and s["architecture"].strip()
          and type(s["modules"]) is list and all(type(k) is str and k.strip() for k in s["modules"])
          and s["modules"] == sorted(set(s["modules"]))
          and type(s["nonzero_modules"]) is int and type(s["available_modules"]) is int
          and 0 < len(s["modules"]) == s["nonzero_modules"] <= s["available_modules"],
          "invalid active worker slot inventory")


def audit(manifest, profile, records):
    """Reject malformed journals. Return activation.audit unchanged for all valid outcomes."""
    _manifest(manifest)
    check(isinstance(records, dict) and tuple(records) == ("hf", "identity", *SERVE),
          "missing, extra or reordered journal entries")
    _identity(profile, records["identity"], records["hf"])
    runs = dict(records["hf"]["runs"])
    inventory = None
    for name in (*HF, *SERVE):
        if name in SERVE:
            entry = records[name]
            check(type(entry) is dict and set(entry) == {"rows", "budget", "slots"}, "artifact fields")
            runs[name] = entry["rows"]
        rows = runs[name]
        check(type(rows) is list and len(rows) == len(manifest), "incomplete run")
        adapted = 0
        for x, r in zip(manifest, rows, strict=True):
            flag = _active(name, x)
            check(type(r) is dict and r.get("adapter") is flag and r.get("request_id") == x["request_id"]
                  and type(r.get("logp")) is list and len(r["logp"]) == x["completion_tokens"],
                  "incorrect route, ordering or token count")
            adapted += flag * x["completion_tokens"]
        if name in SERVE:
            _budget(entry["budget"], manifest, adapted)
            _slots(entry["slots"], adapted)
            if adapted:
                current = digest(entry["slots"])
                check(inventory in (None, current), "worker modules changed across routes")
                inventory = current
    return activation.audit(manifest, runs, manifest_sha256=MANIFEST)
