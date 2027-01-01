"""Post-seal EM bridge for A13 QA. Only standard Python and sibling answer55.

One call is one precommitted schedule, dataset and writer/readout policy.
Pass both externally pinned lowercase SHA-256 digests of canonical JSON
objects (errors.digest). Prefer a zero-argument labels loader that opens an
isolated label store only AFTER validation. It must return dict[int,list[str]]
covering exactly the anonymous questions. A preloaded mapping also works.
Never send the output back to the inference or source-selection processes.

This bridge checks assignments, coverage, board invariants and digest bindings.
It does not authenticate external pins, verify archival custody, or reconstruct
the underlying routing, proposals, decoding, or common random streams. Those
need a separate blind audit before release. Draw zero is the only allowed draw.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import string

# Pin the local dependency by location, including when loaded via spec_from_file_location.
_spec = importlib.util.spec_from_file_location(
    "_answer55_errors", Path(__file__).resolve().parents[1] / "answer55" / "errors.py")
errors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(errors)

DRAW = errors.DRAW
BRANCHES = errors.BRANCHES
INTACT = ("factual", "repeat")
RECORD = set(DRAW) | {"status", "structure", "protocol", "boards", "answers"}
CARD = {"key", "value", "sentence", "paragraph", "reader", "share", "wave"}
require = errors.require
digest = errors.digest


def _norm(text):
    # T1 QA scorer, scoring.py:qa_normalize. Preserve empty normalized aliases.
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _snapshot(obj, expected):
    """Match the pin and freeze a private JSON snapshot before touching labels."""
    require(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected),
            "invalid external commitment")
    try:
        data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
                          ensure_ascii=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise ValueError("noncanonical blind input") from None
    require(hashlib.sha256(data).hexdigest() == expected, "blind input differs from commitment")
    return json.loads(data)


def _slot(card):
    return card["wave"], card["reader"]


def _board(cards, generated, protocol):
    require(type(cards) is list, "missing A13 board")
    prev = (0, -1)
    value_waves, pairs, slots = {}, set(), set()
    for c in cards:
        require(type(c) is dict and set(c) == CARD and
                all(type(c[k]) is str for k in ("key", "value", "sentence")) and
                all(type(c[k]) is int for k in ("wave", "reader", "share", "paragraph")),
                "unexpected A13 card fields")
        w, r = _slot(c)
        require(1 <= w <= (3 if protocol == "fixed" else 4) and 0 <= r < 16 and c["share"] == r and c["paragraph"] >= 0
                and prev < (w, r), "invalid or unordered A13 slot")
        value, title = _norm(c["value"]), _norm(c["key"])
        require(value and value in _norm(c["sentence"]) and value != title,
                "invalid A13 value span")
        if generated:
            # Static edits can intentionally leave dependent posts orphaned.
            require(w == 1 or any(a == w-1 and b != r for a, b in slots),
                    "unreachable generated post")
            require(value_waves.setdefault(value, w) == w and (title, value) not in pairs,
                    "rejected duplicate on a generated board")
            pairs.add((title, value))
        slots.add((w, r))
        prev = (w, r)
    return slots


def _edits(boards, root, category):
    factual = boards["factual"]
    original = {_slot(c): c for c in factual}
    direct = [c for c in factual if _slot(c) != root]
    require(boards["Card"] == direct, "direct deletion did not remove exactly the assigned root")
    require([c for c in boards["sham"] if c["wave"] <= root[0]] ==
            [c for c in factual if c["wave"] <= root[0]], "sham changed the fixed prefix")
    require([c for c in boards["actual"] if _slot(c) <= root] ==
            [c for c in factual if _slot(c) < root], "suppression changed prefix or retained root")
    hard = boards["EWR"]
    for c in hard:
        require(_slot(c) != root and original.get(_slot(c)) == c, "invalid recursive edit")
    require([c for c in hard if c["wave"] <= root[0]] ==
            [c for c in direct if c["wave"] <= root[0]], "recursive edit changed earlier peers")
    require((len(hard) < len(direct)) == (category not in ("shared", "other")),
            "structure and recursive cone disagree")
    survivors = {_slot(c) for c in hard}
    for name in ("Repair", "R0", "RD"):
        kept = []
        for c in boards[name]:
            slot = _slot(c)
            if slot in original:
                require(slot != root and original[slot] == c, "mutation of an original post")
                kept.append(c)
            else:
                require(slot > root, "replacement before deletion")
        if name == "RD":
            require(survivors.issubset(map(_slot, kept)), "RD lost a surviving post")
            require((len(kept) > len(hard)) == (category == "timely"),
                    "recovered original post and timing category disagree")
        else:
            require(kept == (direct if name == "R0" else hard), "wrong repair survivors")


def _validate_records(plan, records, protocol):
    require(type(records) is list and len(records) == len(plan), "incomplete record inventory")
    intact, repeats = {}, {}
    for p, row in zip(plan, records, strict=True):
        require(type(row) is dict and set(row) == RECORD, "unexpected record fields")
        identity = errors.key(row, DRAW)
        require(identity == errors.key(p, DRAW) and row["draw"] == 0 and
                row["protocol"] == protocol and type(row["protocol"]) is str,
                "unmatched assignment, draw or protocol")
        root = _slot(row)
        require(1 <= root[0] <= (3 if protocol == "fixed" else 4) and 0 <= root[1] < 16,
                "invalid A13 source slot")
        status, category = row["status"], row["structure"]
        require(type(status) is str and status in errors.STATUS and
                type(category) is str and category in errors.STRUCTURE and
                (status == "posted") == (category != "no_root"), "inconsistent status")
        branches = BRANCHES if status == "posted" else INTACT
        boards, answers = row["boards"], row["answers"]
        require(all(type(obj) is dict and set(obj) == set(branches) for obj in (boards, answers)),
                "incorrect branch coverage")
        for b in branches:
            slots = _board(boards[b], b not in errors.RULES, protocol)
            if b == "factual":
                require((root in slots) == (status == "posted"), "source and original board disagree")
                if root[0] == 1:
                    require(status != "uncalled", "first-wave A13 slot must be called")
                elif status != "uncalled":
                    require(any(w == root[0]-1 and r != root[1] for w, r in slots),
                            "called reader lacks a possible preceding trigger")
            ans = answers[b]
            require(ans is None or (type(ans) is str and ans.strip() and ans == ans.strip()
                                    and "\n" not in ans and "\r" not in ans),
                    "expected a parsed short answer or None")
        if status == "posted":
            _edits(boards, root, category)
            # paired.cycle reuses identical static readouts within one source.
            # Keep actual, sham and repeat independent to measure replay drift.
            probes = {}
            for b in ("factual", *errors.RULES):
                visible = tuple((c["key"], c["value"], c["sentence"]) for c in boards[b])
                require(probes.setdefault(visible, answers[b]) == answers[b],
                        "inconsistent answer to a reused static request")
        pair = (boards["factual"], answers["factual"])
        require(intact.setdefault(identity[:3], pair) == pair, "inconsistent original trajectory")
        repeat = (boards["repeat"], answers["repeat"])
        require(repeats.setdefault(identity[:3], repeat) == repeat, "inconsistent replay trajectory")
    return intact


def _labels(labels, questions):
    if callable(labels):
        try:
            labels = labels()
        except Exception:
            raise ValueError("isolated label loader failed") from None
    require(type(labels) is dict and all(type(q) is int for q in labels)
            and set(labels) == questions, "require exactly the assigned questions")
    require(all(type(aliases) is list and aliases and
                all(type(x) is str and x.strip() for x in aliases) for aliases in labels.values()),
            "missing or invalid reference aliases")
    return {q: tuple(map(_norm, aliases)) for q, aliases in labels.items()}


def score(plan, records, labels, *, plan_sha256, records_sha256, protocol, binary_policy):
    """Return only anonymous, complete summaries. No partial or single-branch mode.

    protocol='natural' or 'fixed'. binary_policy is the frozen training convention
    (False on MuSiQue, True on HotpotQA and 2Wiki). It only controls annotation
    of the original board. EM is never gated on card values or answer type.
    """
    require(type(protocol) is str and protocol in ("natural", "fixed")
            and type(binary_policy) is bool, "explicit protocol and binary policy required")
    seal = dict(plan_sha256=plan_sha256, archive_sha256=records_sha256,
                complete=True, n_rows=len(plan) if type(plan) is list else 0, protocol=protocol)
    errors.sealed(plan, seal)
    _validate_records(plan, records, protocol)
    # Rebind to independent snapshots. A loader closing over the originals cannot
    # alter the outcomes once access to the labels has been granted.
    plan = _snapshot(plan, plan_sha256)
    records = _snapshot(records, records_sha256)
    intact = _validate_records(plan, records, protocol)
    aliases = _labels(labels, {p["question"] for p in plan})

    strata = []
    for (q, seed, rollout), (board, _) in intact.items():
        targets = aliases[q]
        binary = binary_policy and len(targets) == 1 and targets[0] in ("yes", "no")
        hit = any(_norm(c["value"]) in targets for c in board)
        tag = "binary" if binary else ("alias_present" if hit else "no_alias")
        strata.append(dict(question=q, seed=seed, rollout=rollout, group=tag,
                           archive_sha256=records_sha256))

    covered = {b: dict(assigned=0, parsed=0, unparsed=0) for b in BRANCHES}
    scores = []
    for row in records:
        typed = {}
        for b, answer in row["answers"].items():
            covered[b]["assigned"] += 1
            covered[b]["unparsed" if answer is None else "parsed"] += 1
            correct = answer is not None and _norm(answer) in aliases[row["question"]]
            typed[b] = {"em": int(correct)}
        scores.append(dict({k: row[k] for k in DRAW}, protocol=protocol,
                           archive_sha256=records_sha256, scores=typed,
                           status=row["status"], structure=row["structure"]))
    report = errors.summarize(plan, scores, seal=seal, metric="em", strata=strata)
    overall = report["all"]
    posted = overall["applicable"]["assigned_sources"]
    require(overall["assigned"]["assigned_sources"] == len(plan)
            and overall["assigned"]["questions"] == len(aliases)
            and overall["assigned"]["rollouts"] == len(intact)
            and all(v["parsed"] + v["unparsed"] == v["assigned"] ==
                    (len(plan) if b in INTACT else posted) for b, v in covered.items()),
            "incomplete EM coverage")
    report["em_bridge"] = dict(
        binary_policy=binary_policy, source_rows=len(plan), original_boards=len(intact),
        questions=len(aliases), branches=covered,
        unit="Raw assignment counts. Unparsed answers count as incorrect. "
             "EM is question-weighted in the main report. Never filter on alias groups.")
    return report
