"""Pure CPU side calculation on three authenticated answer57 replay trajectories.

Use audit(factual, sham, actual, wave=w, slot=j, rd=edits["RD"]) for an
accepted post. The caller authenticates the full inventory, call groups and
branch hashes, and supplies the *factual* frozen answer56.static.edits RD board.
This module cannot verify evidence admissibility from compact reader calls.
It never requests a generation, reads a label, or modifies a trajectory.

The population comprises factual posts with at least one original parent in
the hard deletion cone. Children are counted once. Edges count one occurrence
per removed parent of each such child. Surviving co-parents count as support,
not additional interventions. Strata overlap. Missing counters mean zero.
All comparisons target an accepted post at the original wave and reader with
the original exact value. This is neither answer accuracy nor causal attribution
of a specific regenerated token. A triggered call may have several parents.
"""
from collections import Counter, defaultdict
from hashlib import blake2s
import json


DUPLICATE = {"duplicate_value", "duplicate_pair", "duplicate_reader_value"}
FIXED = "fixed_readout_w4"


def _check(test, message):
    if not test:
        raise ValueError(message)


def _pos(card):
    return card["wave"], card["reader"]


def _parents(cards, child, links):
    w, r = child
    return {k for k, c in cards.items() if k[0] == w - 1 and k[1] != r and c["value"] in links}


def _stream(row, c, action, cap):
    raw = json.dumps([20261126, row["episode"], action], ensure_ascii=False, separators=(",", ":")).encode()
    seed = int.from_bytes(blake2s(raw, digest_size=8).digest(), "big") >> 1
    _check(c["action"] == action and type(c["seed"]) is int and c["seed"] == seed and
           c["cap"] == cap, "changed branch stream or role budget")


def _index(row, mask=None):
    waves = row["waves"]
    fixed = row.get("protocol") == FIXED
    _check(row.get("protocol") in (None, FIXED) and row["cell"] == "A1" and
           row["width"] == row["share_count"] == 16 and row["em"] is row["f1"] is None,
           "expected an unscored A13 trajectory")
    _check((len(waves) == 4 if fixed else 2 <= len(waves) <= 5) and
           waves[-1]["answerer"] and not waves[-1]["readers"], "invalid terminal wave")
    _check(row["episode"] == f'I8:A1:16:{row["problem"]}:{row["replicate"]}', "invalid episode")
    cap = waves[-1]["answerer"]["cap"]
    _check(cap in (16, 32), "unexpected answer cap")
    cards, calls, parents = {}, {}, {}
    for i, layer in enumerate(waves, 1):
        _check(layer["wave"] == i and layer["board_before"] == list(cards.values()),
               "invalid cumulative history")
        if layer["answerer"] is not None:
            _stream(row, layer["answerer"], f"wave:{i}:answerer", cap)
        slots = [a["reader"] for a in layer["readers"]]
        _check(slots == sorted(set(slots)) and (i > 1 or slots == list(range(16))),
               "incorrect reader order")
        for a in layer["readers"]:
            r = a["reader"]
            k = i, r
            c = a["call"]
            _check(type(r) is int and 0 <= r < 16 and r == a["share"] and
                   c["action"] == f"wave:{i}:reader:{r}" and
                   a["posted"] is (a["check"] == "posted"), "invalid reader action")
            _check(c.get("suppressed", False) is (k == mask), "unexpected suppression")
            if k == mask:
                _check(c["text"] == "NONE" and a["check"] == "none" and a["card"] is None,
                       "source not suppressed")
            else:
                _stream(row, c, f"wave:{i}:reader:{r}", 2 * cap)
            calls[k] = a
            ps = _parents(cards, k, a["triggers"])
            _check((i == 1 or ps) and {cards[z]["value"] for z in ps} == set(a["triggers"]),
                   "missing factual trigger parent")
            parents[k] = ps
            if a["posted"]:
                _check(a["card"]["reader"] == r, "card writer changed")
                cards[k] = dict(a["card"], wave=i, share=r)
        _check(layer["board"] == list(cards.values()), "inconsistent accepted cards")
    if mask is not None:
        _check(mask in calls, "absent intervention")
    end = len(waves)
    # Natural answers can terminate with a nonempty frontier. A forced final
    # response before wave five instead denotes an exhausted frontier.
    early = not fixed and end < 5 and not waves[-1]["final_answerer"]
    empty = not fixed and end < 5 and waves[-1]["final_answerer"]
    return dict(cards=cards, calls=calls, parents=parents, end=end, early=early, empty=empty)


def _validate_pair(factual, sham, actual, root):
    w, j = root
    for peer in (actual, sham):
        _check(all(factual.get(k) == peer.get(k) for k in
                   ("problem", "episode", "replicate", "protocol")), "unpaired trajectory")
    _check(sham["waves"][:w] == factual["waves"][:w] and
           actual["waves"][:w-1] == factual["waves"][:w-1], "prefix mismatch")
    first = factual["waves"][w-1]
    edited = actual["waves"][w-1]
    _check(first["answerer"] == edited["answerer"] and first["board_before"] == edited["board_before"],
           "target-wave history changed")
    for a, b in zip(first["readers"], edited["readers"], strict=True):
        _check(a["reader"] == b["reader"] and a["triggers"] == b["triggers"] and
               (a["reader"] == j or a["call"] == b["call"]) and
               (a["reader"] >= j or a == b), "target-wave peer changed")


def _static(f, root, rd):
    original = f["cards"]
    kept = {_pos(c): c for c in rd}
    _check(list(kept) == sorted(set(kept)) and len(kept) == len(rd) and root not in kept,
           "noncanonical RD board")
    additions = {}
    for k, card in kept.items():
        if k in original:
            _check(card == original[k], "mutated RD survivor")
            continue
        entry = f["calls"].get(k)
        _check(k > root and entry and entry["check"] in DUPLICATE and
               entry["card"]["value"] == card["value"] and
               (k[0] == 1 or _parents(kept, k, entry["triggers"])), "invalid RD insertion")
        additions[k] = card
    hard, one, touched = {root}, {root}, {}
    for k in original:
        if k == root:
            continue
        links = f["calls"][k]["triggers"]
        eligible = k[0] <= root[0] or bool(_parents(kept, k, links))
        _check(eligible == (k in kept), "incorrect RD survival")
        ps = f["parents"][k]
        lost = ps & hard
        if lost:
            touched[k] = lost
            if lost == ps:
                hard.add(k)
                if k[0] == root[0] + 1:
                    one.add(k)
    _check(set(original) - hard <= set(kept), "RD lost a hard survivor")
    return one, hard, kept, additions, touched


def _state(branch, child, value):
    post = branch["cards"].get(child)
    if post is not None:
        return "same" if post["value"] == value else "changed"
    if child in branch["calls"]:
        return "rejected"
    return "uncalled"


def _outcomes(f, sham, actual, child, predictions):
    """A reader can be called, reject the original proposal, or write a new value."""
    source = f["calls"][child]
    value = f["cards"][child]["value"]
    out = Counter(n=1)
    statuses = []
    for label, branch in (("sham", sham), ("actual", actual)):
        state = _state(branch, child, value)
        statuses.append(state)
        out[f"{label}_{state}"] += 1
        entry = branch["calls"].get(child)
        if entry is None:
            if child[0] >= branch["end"] and branch["early"]:
                reason = "early_stop"
            elif child[0] >= branch["end"] and branch["empty"]:
                reason = "empty_frontier"
            else:
                reason = "not_routed"
            out[f"{label}_uncalled_{reason}"] += 1
        else:
            out[f"{label}_called"] += 1
            out[f"{label}_abstained"] += int(entry["check"] == "none")
            out[f"{label}_triggers_changed"] += int(entry["triggers"] != source["triggers"])
            out[f"{label}_new_trigger"] += int(bool(set(entry["triggers"]) - set(source["triggers"])))
            out[f"{label}_reader_text_changed"] += int(entry["call"]["text"] != source["call"]["text"])
        for rule, predicted in predictions.items():
            observed = state == "same"
            out[f"{rule}_{label}_error"] += int(predicted != observed)
            out[f"{rule}_{label}_false_keep"] += int(predicted and not observed)
            out[f"{rule}_{label}_false_drop"] += int(not predicted and observed)
    for rule, pred in predictions.items():
        out[f"{rule}_keep"] += int(pred)
    out["sham_noise"] += int(statuses[0] != "same")
    out["sham_actual_state_changed"] += int(statuses[0] != statuses[1])
    out["sham_same_actual_lost"] += int(statuses[0] == "same" and statuses[1] != "same")
    out["sham_lost_actual_same"] += int(statuses[0] != "same" and statuses[1] == "same")
    out["both_same"] += int(statuses == ["same", "same"])
    out["both_lost"] += int("same" not in statuses)
    for a, b in (("one", "hard"), ("hard", "rd"), ("one", "rd")):
        out[f"{a}_{b}_disagree"] += int(predictions[a] != predictions[b])
    return out


def _candidates(cards, parent, child, value, root, root_value):
    """Exact parent value only. Separate non-child from strict third-reader support."""
    available = {k for k, c in cards.items() if c["value"] == value and k != parent}
    timely = {k for k in available if k[0] == child[0]-1}
    usable = {k for k in timely if k[1] != child[1]}
    third = {k for k in usable if k[1] not in (root[1], parent[1])}
    late = {k for k in available if k[0] >= child[0]}
    early = available - timely - late
    return dict(timely=bool(usable), third_timely=bool(third),
                root_value_third_timely=bool(third) and root_value == value,
                self_timely=bool(timely - usable), self_only=bool(timely) and not usable,
                late=bool(late), late_only=bool(late) and not (timely or early),
                earlier=bool(early), no_candidate=not available)


def _live_edge(branch, child, parent, value, root, root_value, label):
    flags = _candidates(branch["cards"], parent, child, value, root, root_value)
    ps = branch["parents"].get(child, set())
    matching = {k for k in ps if branch["cards"][k]["value"] == value}
    counts = Counter({f"{label}_{flag}": int(yes) for flag, yes in flags.items()})
    counts[f"{label}_original_edge"] = int(parent in matching)
    counts[f"{label}_replacement_edge"] = int(bool(matching - {parent}))
    counts[f"{label}_third_edge"] = int(any(k[1] not in (root[1], parent[1]) for k in matching))
    counts[f"{label}_other_trigger"] = int(bool(ps - matching))
    counts[f"{label}_only_other_trigger"] = int(bool(ps) and not matching)
    return counts


def _accumulate(target, labels, event):
    for name in labels:
        target[name].update(event)


def audit(factual, sham, actual, *, wave, slot, rd):
    """Return additive anonymous integer counters. No root-level category is used.

    rd is the ordered list of cards, not a model reply. 'next' and 'deep'
    measure distance from this root. 'exclusive' denotes hard-removed children,
    including children with multiple parents all in the deletion cone. 'shared'
    means a co-parent survives. 'rd_direct' uses an admitted duplicate, while
    'rd_indirect' relies exclusively on recovered original parents.
    """
    _check(type(wave) is int and type(slot) is int and 1 <= wave <= 4 and 0 <= slot < 16,
           "invalid root")
    root = wave, slot
    f, s, a = _index(factual), _index(sham), _index(actual, root)
    _check(root in f["cards"], "root was not posted")
    _validate_pair(factual, sham, actual, root)
    for branch in (s, a):
        for k in f["calls"].keys() & branch["calls"].keys():
            if k[0] > wave:
                old, new = f["calls"][k]["call"], branch["calls"][k]["call"]
                _check((old["seed"], old["cap"]) == (new["seed"], new["cap"]), "reader stream changed")
    one, hard, kept, added, touched = _static(f, root, rd)
    root_value = f["cards"][root]["value"]
    children, edges = defaultdict(Counter), defaultdict(Counter)
    summary = Counter(roots=1, children=len(touched), edges=sum(map(len, touched.values())),
                      hard_lost=len(hard)-1, one_lost=len(one)-1, rd_insertions=len(added),
                      rd_saved=len(hard & set(kept)), leaf=int(not touched))
    for name, branch in (("factual", f), ("sham", s), ("actual", a)):
        summary[name+"_early_stop"] = int(branch["early"])
        summary[name+"_empty_frontier_stop"] = int(branch["empty"])
    for child, removed_parents in touched.items():
        flags = {"all", "next" if child[0] == wave+1 else "deep",
                 "exclusive" if child in hard else "shared"}
        if len(f["parents"][child]) > 1:
            flags.add("multi_parent")
        if child in hard and child in kept:
            support = _parents(kept, child, f["calls"][child]["triggers"])
            flags.add("rd_direct" if set(added) & support else "rd_indirect")
            flags.add("rd_saved")
        elif child in hard:
            flags.add("rd_lost")
        pred = dict(one=child not in one, hard=child not in hard, rd=child in kept)
        event = _outcomes(f, s, a, child, pred)
        child_flags = flags.copy()
        for parent in removed_parents:
            value = f["cards"][parent]["value"]
            static = _candidates(added, parent, child, value, root, root_value)
            tags = {"rd_"+k for k, exists in static.items() if exists}
            child_flags.update(tags)
            item = event.copy()
            item.update(_live_edge(a, child, parent, value, root, root_value, "actual"))
            item.update(_live_edge(s, child, parent, value, root, root_value, "sham"))
            item["parent_has_root_value"] += int(value == root_value)
            item["parent_is_root"] += int(parent == root)
            _accumulate(edges, flags | tags, item)
        _accumulate(children, child_flags, event)
    def pack(table):
        return {name: dict(c) for name, c in sorted(table.items())}
    return dict(summary=dict(summary), children=pack(children), edges=pack(edges))
