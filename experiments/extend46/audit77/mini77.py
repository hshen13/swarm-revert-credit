"""Offline synthetic contract test. Run python -B audit77/mini77.py.

No model, tokenizer snapshot, dataset, torch, generation, qualification or writes.
The two replay implementations and scoring / audit fragments are frozen source.
Card parsing, non-paired query construction, prompts, tokens, torch and likelihoods
are fixtures. The synthetic duplicate suffix stresses indexing, not alias policy.
"""
import ast
from contextlib import nullcontext
import hashlib
from hashlib import sha256
import json
import math
from pathlib import Path
from textwrap import dedent
from time import monotonic
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "learning/learning46.py": "a857c5075113335068bc90f6dfc4aa25c74417cd1accd6b5baa58c55391549db",
    "learning/audit46.py": "4b65144c4bd6a15bdecca210ab87098edb8d8e298413866ff9bd2dd9f3bad723",
    "fit48/teacher48.py": "04b0626ca3b613d548578e70c100bc02418d9c3fae66f2c465308a92d48aacbb",
    "fit48/upgrade.py": "24b87f99d65c7b8032f432e6cf615f0d1800b2d16c0a6682ddedd53a0034d5f3",
    "fit50/teacher50.py": "25400c934343baa6032bf04c537c7054cc20faacb61c7cb570066d9a82b4a82f",
    "fit50/audit_union.py": "5a7054db8e28e8e0785c3f54ab3afd9cd4c3564a2fd657ac0c453909e8bc2989",
    "audit63/depth63.py": "60dfdd24c6aa389ce59034e7a73a24565bc12580495f40c2877548432302c955",
    "second/preflight.py": "313af9aaab09fcb272b5eab8948ff55633fb18d91c73904ec3896d141d088aa7",
}
ARMS = {"F-CS": "D", "S": "H", "SHUFFLE": "H", "MATCH": "H",
        "R0": "P", "RD": "P", "F-GS": "G", "F-GP": "G"}
STOPS = [1, 130073]  # Generation only. Teacher-forced requests cannot set stops.


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fields(record, **expected):
    for k, v in expected.items():
        check(record[k] == v, "incorrect " + k)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def source(name):
    data = (ROOT / name).read_bytes()
    check(sha256(data).hexdigest() == PINS[name], "source drift " + name)
    return data.decode("utf-8")


def extract(name, names, **inputs):
    """Load just the named definitions. Bind imports inside scorers to local fixtures."""
    class Inject(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            check(node.level == 1 and node.module == "learning46" and
                  all(a.name in inputs for a in node.names), "unexpected dependency")
            return None

        def visit_Import(self, node):
            check([a.name for a in node.names] == ["torch"] and "torch" in inputs,
                  "unexpected dependency")
            return None

    wanted = set(names.split())
    module = ast.parse(source(name))
    module.body = [n for n in module.body if
                   (isinstance(n, ast.FunctionDef) and n.name in wanted) or
                   (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in wanted)]
    check(len(module.body) == len(wanted), "missing frozen definition")
    exec(compile(Inject().visit(module), name, "exec"), inputs)
    return SimpleNamespace(**{k: inputs[k] for k in wanted})


class Synthetic:
    bos_token_id, eos_token_id, pad_token_id = 0, 1, 1

    @property
    def tokenizer(self):
        return self

    def encode(self, text, add_special_tokens=True):
        body = [v + 2 for v in text.encode()]
        return [self.bos_token_id, *body, STOPS[1]] if add_special_tokens else body

    @staticmethod
    def aliases(names):
        return [[s] for s in names]


def policy_text(q, cards, final):
    check(final, "expected final request")
    return q["id"] + "|" + "|".join(c["key"] + ":" + c["value"] for c in cards)


def sync(tok, item, request, cards, group):
    return [dict(prompt_ids=tok.encode(request), temperature=1.,
                 completion_ids=tok.encode("ANSWER: " + s, add_special_tokens=False))
            for s in item.answers], group


def card(text, reader, hand, docs, history, accepted):
    if any(c["value"] == text for c in history + accepted):
        return "duplicate_value", None
    return "posted", dict(value=text, reader=reader, key=f"stub{reader}", sentence=text)


def example(name, layers):
    waves, board = [], []
    for wave, layer in enumerate(layers, 1):
        previous, readers = board[:], []
        for r, text, triggers in layer:
            status, c = card(text, r, None, None, board, [])
            readers.append(dict(reader=r, share=r, posted=c is not None, check=status,
                                triggers=triggers, call={"text": text}))
            if c is not None:
                board.append(dict(c, share=r, wave=wave))
        waves.append(dict(board_before=previous, board=board[:], wave=wave, readers=readers))
    return dict(episode="ep-" + name, problem=name, waves=waves, share_count=16)


def fixtures():
    rows = [example("empty", [[]]),
            example("shared", [[(0, "u", []), (1, "v", [])], [(2, "w", ["u", "v"])]])]
    for name, spare in (("chain", None), ("rescue", 3), ("self", 1)):
        first = [(0, "a", [])] + ([(spare, "a", [])] if spare is not None else [])
        rows.append(example(name, [first, [(1, "b", ["a"])], [(2, "c", ["b"])]]))
    tasks, items = {}, {}
    for row in rows:
        name = row["problem"]
        q = dict(id=name, evidence=[])
        aliases = ["t", "longer", "t"]
        tasks[name] = q, aliases
        task = SimpleNamespace(question=name, supporting=(), policy_evidence_indices=range)
        items[name] = SimpleNamespace(policy_input=lambda t=task: t, answers=aliases, q=q)
    return rows, items, tasks


def edit(board, links, index, recursive):
    """Independent hard erasure by parent closure over original posts."""
    lost = {index}
    for j, c in enumerate(board):
        if not recursive or c["wave"] <= board[index]["wave"]:
            continue
        parents = {k for k, b in enumerate(board) if b["wave"] + 1 == c["wave"]
                   and b["reader"] != c["reader"]
                   and b["value"] in links[c["wave"], c["reader"]]}
        check(parents, "missing synthetic parent")
        if parents <= lost:
            lost.add(j)
    return [b for k, b in enumerate(board) if k not in lost], set()


def cone(board, writes, index):
    kept, _ = edit(board, {k: a["triggers"] for k, a in writes.items()}, index, True)
    return {i for i, c in enumerate(board) if c not in kept}, set()


def batches(base, calls):
    check(base == "minicpm5_2b", "wrong batch base")
    def width(pair):
        return len(pair[0]["prompt_ids"]) + len(pair[0]["completion_ids"])
    pending = sorted(calls, key=width, reverse=True)
    while pending:
        n = min(8, max(1, 3584 // width(pending[0])))
        yield pending[:n]
        pending = pending[n:]


class Policy:
    training = True

    def train(self, mode):
        self.training = mode

    def eval(self):
        self.train(False)


class Matrix(list):
    def __getitem__(self, key):
        value = super().__getitem__(key)
        return Matrix(value) if isinstance(key, slice) else value

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self)


def synthetic_replay(policy, batch, pad):
    check(not policy.training and pad == 1, "fixture mode or pad")
    # A synthetic mask discards a positive sentinel in right-padding slots.
    width = max(len(c["completion_ids"]) for c, _ in batch)
    values, mask = Matrix(), Matrix()
    for c, i in batch:
        n = len(c["completion_ids"])
        values.append(Matrix([-1. - i / 128] * n + [1.] * (width - n)))
        mask.append(slice(0, n))
    return values, mask


class Trial:
    def __init__(self):
        check(__debug__, "run without -O")
        self.rows, self.items, self.tasks = fixtures()
        self.tok = Synthetic()
        self.policy = Policy()
        self.base = extract("second/preflight.py", "KEY").KEY
        check("stops == [1,130073] and (tok.bos_token_id,tok.eos_token_id,tok.pad_token_id) == (0,1,1)"
              in source("second/preflight.py"), "Mini token constants changed")
        self.depth = extract("audit63/depth63.py", "slot replay DUPLICATES")
        self.learning = extract("learning/learning46.py",
            "PAIR GROUP DUPLICATE key require digest reconstruct paired_queries",
            sha256=sha256, json=json, cone=cone, sentences=lambda t, h: h, sync_query=sync,
            final_board_request=lambda item, row, cards: policy_text(item.q, cards, True),
            check_card=lambda *args, **kw: (*card(args[0], args[1], None, None, *args[4:]), None, None))
        self.teacher = extract("fit48/teacher48.py", "PATH score_board_queries",
            torch=SimpleNamespace(no_grad=nullcontext, __version__="fixture"), QWEN=self.base,
            sha256=sha256, json=json, math=math, monotonic=monotonic,
            training_replay_batches=batches, right_padded_replay=synthetic_replay)
        self.scorer = extract("fit50/teacher50.py", "PATH union_score", sha256=sha256,
            math=math, json=json, board_queries=self.nonpaired,
            score_board_queries=self.teacher.score_board_queries, **vars(self.learning))
        self.independent = extract("learning/audit46.py", "replay46",
            card=card, hands_for=lambda q: range(16), digest=digest)
        self.verifier = extract("fit50/audit_union.py", "verify_union", check=check, digest=digest,
            fields=fields, policy_text=policy_text, edit=edit, replay46=self.independent.replay46,
            math=math, hashlib=hashlib, json=json)
        # Same two substitutions to the enclosing batch audit as fit50/upgrade.py.
        audit = extract("fit48/upgrade.py", "AUDIT").AUDIT
        audit = audit.replace("trainer_forward48", "trainer_union50").replace(
            "calls=[c for group in teacher for c in group]",
            "calls=verify_union(arm,rows,tasks,prompts,data)")
        check(audit.count("verify_union(") == 1, "batch hook")
        self.audit = compile(dedent(audit), "synthetic-batch-audit", "exec")

    def nonpaired(self, tok, rows, items, *, include_empty_factual, include_edits, card_only):
        check(include_empty_factual, "empty board removed")
        out = []
        for row in rows:
            item = items[row["problem"]]
            board = row["waves"][-1]["board"]
            views = [board]
            if include_edits:
                views.extend(self.depth.replay(None, row, item.q, i, False, 0 if card_only else None)
                             for i in range(len(board)))
            for cards in views:
                out.append(sync(tok, item, policy_text(item.q, cards, True), cards, len(out))[0])
        return out, {}, {}, {}

    def score(self, arm):
        check(arm in ARMS, "unknown fixture arm")
        return self.scorer.union_score(arm, self.tok, (self.policy, None, None, 1),
                                       self.rows, self.items, None, None)

    def verify(self, arm, data):
        exec(self.audit, dict(arm=arm, data=data, BASE=self.base, rows=self.rows, tasks=self.tasks,
             prompts=self.tok, paths=data["score_paths"], logps=data["log_scores"],
             check=check, fields=fields, math=math, verify_union=self.verifier.verify_union))
        # Fixture oracle in addition to the frozen checks. No claim about genuine logits.
        for i, c in enumerate(data["union_calls"]):
            check(c["tokens"] == [-1. - i / 128] * c["completion_tokens"], "fixture logits")
        check(data["log_scores"] == [[math.fsum(c["tokens"]) for c in g]
              for g in data["trainer_calls"]], "fixture sums")


def run():
    t = Trial()
    before = digest(t.rows)
    results = {}
    for arm in ARMS:
        _, data = t.score(arm)
        t.verify(arm, data)
        check(digest(t.rows) == before and t.policy.training, "mutated fixture")
        results[arm] = data["union_sha256"]
    check(len(set(results.values())) == 1, "arm-dependent union")
    return dict(scope="synthetic logic only", model_loaded=False, training=False,
                arms=len(results), rows=len(t.rows), union_sha256=results["RD"],
                physical_calls=len(data["union_calls"]), microbatches=len(data["microbatches"]),
                groups={k: len(g) for k, g in data["union_index"].items()})


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
