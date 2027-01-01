"""In-memory synthetic relay archive. CPU only, no predictions or scoring.

    run_id = ...  # independent, fresh run receipt (64 lowercase hex digits)
    raw, seal = capture(snapshot=0, run_id=run_id)
    # Retain the seal and expected run settings separately from the payload.
    checked = verify(raw, sha256_hex=seal, snapshot=0, run_id=run_id)

Use snapshot 0 or 1 from the frozen request manifest. Only the prompt LENGTHS
are from the offline tokenizer records. Prompt IDs, stops, completions and
clock ticks are fixtures. A real engine cannot be passed to this module.
"""
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "0a635c296a1e30b1a3ff7da003ca854c3315ef2a248377591ba0139244a4a32b"
PLAN = "9996ef05c75c85a4033086da4aff98ad1304e5d839f6048fb1438d2b08624cc3"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def h(raw):
    return sha256(raw).hexdigest()


sys.path.insert(0, str(ROOT / "audit74"))
need(h((ROOT/"audit74/requests74.py").read_bytes()) == SOURCE, "unexpected request builder")
import requests74 as plan

engine = plan.engine53
for module, pin in ((plan, SOURCE), (engine, plan.PINS["relay53/engine53.py"])):
    need(h(Path(module.__file__).read_bytes()) == pin, "wrong imported module")
wire = plan.wire


@lru_cache(maxsize=1)
def _frozen():
    generated, _ = plan.build()
    raw = wire(generated)
    checked, stream = plan.verify(raw, sha256_hex=PLAN)
    return raw, plan.submission_groups(checked, stream)


def _settings(snapshot, run_id, mode):
    need(type(snapshot) is int and snapshot in (0, 1), "expected frozen snapshot index")
    need(type(run_id) is str and re.fullmatch("[0-9a-f]{64}", run_id), "invalid run receipt")
    need(type(mode) is str and mode in engine.MODES, "invalid simulated mode")
    raw, pairs = _frozen()
    need(h(raw) == PLAN, "changed request manifest")
    doc = json.loads(raw)
    header = dict(schema="synthetic-join-75", simulation_only=True, run_id=run_id,
                  snapshot=snapshot, profile=doc["snapshots"][snapshot], mode=mode,
                  plan=PLAN, builder=SOURCE, wrapper=plan.PINS["relay53/engine53.py"])
    return header, doc["entries"], pairs


class _Toy:
    """Synthetic IDs depend only on the tokenizer profile and visible prompt."""
    eos_token_id = 0

    def __init__(self, header, entries, pairs):
        profile = header["profile"]["tokenizer"]
        self.ids = {}
        for row, q in zip(entries, (q for batch in pairs for q in batch), strict=True):
            key = (q.system, q.text)
            n = row["chat_tokens"][header["snapshot"]]
            prefix = tuple(sha256(wire([profile, *key])).digest())
            ids = prefix + (256,)*(n-len(prefix))
            need(len(ids) == n and self.ids.setdefault(key, ids) == ids, "inconsistent input length")
        need(len(self.ids) == len(set(self.ids.values())) == 180, "mock input collision")

    def apply_chat_template(self, messages, **kwargs):
        need(kwargs == dict(tokenize=True, add_generation_prompt=True, return_dict=False,
                            enable_thinking=False) and
             [m["role"] for m in messages] == ["system", "user"], "changed chat template")
        return self.ids[tuple(m["content"] for m in messages)]

    def decode(self, ids, skip_special_tokens):
        need(skip_special_tokens is False and ids == [1], "unexpected mock completion")
        return "!"


def _clock(header):
    # External mock clock only. The receipt is never part of any Request or
    # completion. Separate attempts can have identical prompt and output bytes.
    return int(h(wire(["clock", header]))[:12], 16)


class _Sim:
    stops = [0]

    def __init__(self, tokenizer, header):
        self.tokenizer = tokenizer
        self.lora = None if header["mode"] == "base" else SimpleNamespace(lora_int_id=1)
        self.tick = _clock(header)

    def generate(self, requests, temperature):
        need(temperature == .7 and len(requests) == 2, "bad dispatch")
        for q in requests:
            ids = engine.render(self.tokenizer, q)
            yield dict(problem=q.problem, episode=q.episode, action=q.action, seed=q.seed,
                       cap=q.cap, adapter=self.lora is not None, temperature=temperature,
                       thinking=False, prompt_ids=ids, prompt_tokens=len(ids), cached_prompt_tokens=0,
                       completion_ids=[1, 0], completion_tokens=2, text="!", finish="stop",
                       start=self.tick, end=self.tick+1)
            self.tick += 1


def _reconcile(header, entries, pairs, saved=None):
    tok = _Toy(header, entries, pairs)
    source = dict(engine=_Sim(tok, header)) if saved is None else dict(saved=saved)
    proxy = engine.Grouped(tok, [0], header["mode"], **source)
    run = h(wire(header))
    start = _clock(header)
    slots, by_group = set(), []
    for g, pair in enumerate(pairs):
        # One original wave-2/wave-3 pair per submission. No extra IDs, seed
        # changes, deduplication, model-specific filtering or batch retries.
        calls = proxy.generate(pair)
        joined = []
        for p, (q, call) in enumerate(zip(pair, calls, strict=True)):
            i = 2*g+p
            r = entries[i]
            key = engine.digest(asdict(q))
            native = engine.digest([header["mode"], g, p, key])
            need((r["group"], r["position"], r["log_id"]) == (g, p, f"r74-{i:04d}")
                 and (call["group"], call["position"], call["request_id"]) == (g, p, native)
                 and r["request"] == call["request"] == key, "position mismatch")
            need(call["prompt_tokens"] == r["chat_tokens"][header["snapshot"]]
                 and call["completion_ids"] == [1, 0] and call["cached_prompt_tokens"] == 0
                 and wire({k:call[k] for k in engine.TIMING if k in call}) ==
                     wire(dict(start=start+i, end=start+i+1)), "wrong simulated event")
            # Native IDs do not include the model or run. Never export one
            # alone as a key. Bind the entire response to the run and slot.
            slot = h(wire([run, r["log_id"], g, p, native]))
            need(slot not in slots, "duplicate slot")
            slots.add(slot)
            joined.append(dict(log_id=r["log_id"], position=p, slot=slot,
                               response=h(wire([slot, call]))))
        by_group.append(dict(group=g, entries=joined, seal=h(wire([run, g, joined]))))
    archive = proxy.finish()
    stats = archive["stats"]
    need(len(slots) == stats["calls"] == header["profile"]["calls"] == 1728
         and stats["submissions"] == [2]*864
         and stats["prompt_tokens"] == header["profile"]["prompt_tokens"]
         and stats["completion_tokens"] == 2*len(slots)
         and stats["total_tokens"] <= header["profile"]["max_total_tokens"], "budget mismatch")
    return dict(header=header, run=run, archive=archive, index=by_group)


def capture(*, snapshot, run_id, mode="base"):
    """Return canonical bytes and detached SHA-256. No file or engine argument."""
    raw = wire(_reconcile(*_settings(snapshot, run_id, mode)))
    return raw, h(raw)


def verify(raw, *, sha256_hex, snapshot, run_id, mode="base"):
    """Check the whole archive before releasing even the first group index."""
    need(type(raw) is bytes and type(sha256_hex) is str and sha256_hex == h(raw), "wrong detached seal")
    header, entries, pairs = _settings(snapshot, run_id, mode)
    try:
        box = json.loads(raw.decode("utf-8"))
        need(type(box) is dict and set(box) == {"header","run","archive","index"}
             and raw == wire(box), "noncanonical payload")
        need(wire(box["header"]) == wire(header) and box["run"] == h(wire(header)), "unexpected run")
        archive = box["archive"]
        need(type(archive) is dict and type(archive["groups"]) is list
             and len(archive["groups"]) == 864 and all(type(group) is list and len(group) == 2
             for group in archive["groups"]), "incomplete archive")
        checked = _reconcile(header, entries, pairs, saved=archive)
        need(raw == wire(checked), "index or archive mismatch")
    except (TypeError, AttributeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid simulation record") from exc
    return dict(simulation_only=True, sha256=sha256_hex, run=checked["run"], index=checked["index"],
                groups=864, calls=1728, mock_prompt_tokens=archive["stats"]["prompt_tokens"],
                mock_completion_tokens=archive["stats"]["completion_tokens"])


if __name__ == "__main__":
    summaries = []
    for snapshot in range(2):
        opts = dict(snapshot=snapshot, run_id=h(wire(["join75-smoke",snapshot])))
        raw, seal = capture(**opts)
        result = verify(raw, sha256_hex=seal, **opts)
        result["index_sha256"] = h(wire(result.pop("index")))
        summaries.append(result)
    print(json.dumps(summaries, sort_keys=True))
