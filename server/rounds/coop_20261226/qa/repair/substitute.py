"""F-RP. Replay admissible duplicates only on counterfactual training boards."""
from hashlib import sha256
import json

from .ours_a21 import cone
from .ours_a21_response import final_board_request, sync_query
from .ours_v4 import check_card, sentences


DUPLICATE = {"duplicate_value", "duplicate_pair", "duplicate_reader_value"}


def digest(board):
    return sha256(json.dumps(board, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def key(card):
    return card["wave"], card["reader"]


def substitute(task, numbered, waves, writes, index):
    """Reproduce the recorded deletion cone and the 600-card repair diagnostic.

    Only evidence, recorded routing and recorded proposals enter this function.
    No fresh generations or further trigger propagation to erased accepted cards.
    The call to the likelihood scorer is separate and receives the resulting board.
    """
    board = waves[-1]["board"]
    root = key(board[index])
    removed, shared = cone(board, writes, index)
    keep = {key(c): c for i, c in enumerate(board) if i not in removed}
    repaired, checked, inserted = [], [], []
    for layer in waves:
        w = layer["wave"]
        current = []
        for proposal in layer["readers"]:
            r = proposal["reader"]
            slot = w, r
            if slot in keep:
                current.append(keep[slot])
                continue
            if slot <= root or proposal["check"] not in DUPLICATE:
                continue
            # A surviving copy must be in the *preceding* wave, from another
            # reader, and match a trigger recorded for the original call.
            if w > 1 and not any(c["wave"] == w - 1 and c["reader"] != r
                                 and c["value"] in proposal["triggers"] for c in repaired):
                checked.append([w, r, "trigger_lost"])
                continue
            status, card, _, _ = check_card(
                proposal["call"]["text"], r, numbered[proposal["share"]], task.question,
                repaired, current, value_only=True, reject_duplicate_value=True)
            checked.append([w, r, status])
            if status == "posted":
                current.append(dict(card, share=proposal["share"], wave=w))
                inserted.append([w, r])
        repaired.extend(current)
    if [c for c in repaired if key(c) in keep] != list(keep.values()) or any(key(c) == root for c in repaired):
        raise ValueError("survivors reordered or deleted action reintroduced")
    trace = dict(removed=sorted(removed), checked=checked, inserted=inserted,
                 erased_sha256=digest(list(keep.values())), repaired_sha256=digest(repaired))
    return repaired, shared, trace


def repair_queries(tokenizer, rows, items, original_edits, original_shared):
    """A second inventory for substitutions only. Never append to the S batch."""
    queries, actions_by_edit, traces, seen = [], {}, {}, set()
    def enqueue(item, row, cards):
        request = final_board_request(item, row, cards)
        actions, selection = sync_query(tokenizer, item, request, cards, len(queries))
        queries.append(actions)
        return selection

    for row in rows:
        item = items[row["problem"]]
        task = item.policy_input()
        if task.supporting:
            raise ValueError("support hints forbidden")
        numbered = [sentences(task, hand) for hand in task.policy_evidence_indices(row["share_count"])]
        ep, waves = row["episode"], row["waves"]
        board = waves[-1]["board"]
        writes = {(layer["wave"], w["reader"]): w for layer in waves for w in layer["readers"]}
        if (ep in seen or waves[0]["board_before"]
                or len(writes) != sum(len(w["readers"]) for w in waves)
                or list(writes) != sorted(writes)
                or any(w["share"] != w["reader"] or w["posted"] != (w["check"] == "posted")
                       for w in writes.values())
                or [key(c) for c in board] != [k for k, w in writes.items() if w["posted"]]):
            raise ValueError("invalid factual write inventory")

        seen.add(ep)
        for i, present in enumerate(board):
            action = (ep, *key(present))
            repaired, shared, traces[action] = substitute(task, numbered, waves, writes, i)
            if shared != original_shared[action]:
                raise ValueError("dependency disagreement")
            if traces[action]["inserted"]:
                actions_by_edit[action] = enqueue(item, row, repaired)
    if list(traces) != list(original_edits):
        raise ValueError("baseline edit inventory does not match trace")
    return queries, actions_by_edit, traces


def repair_counts(edits):
    traces = [e["repair"] for e in edits]
    differences = [abs(e["scores"][1] - e["baseline_scores"][1])
                   for e in edits if e["baseline_scores"] is not None]
    return dict(edits=len(edits), cascades=sum(len(t["removed"]) > 1 for t in traces),
                candidates=sum(len(t["checked"]) for t in traces),
                lost_trigger=sum(s == "trigger_lost" for t in traces for _, _, s in t["checked"]),
                repaired_edits=sum(bool(t["inserted"]) for t in traces),
                insertions=sum(len(t["inserted"]) for t in traces),
                diagnostic_boards=len(differences),
                changed_scores=sum(d > 0 for d in differences),
                changed_gt_1em6=sum(d > 1e-6 for d in differences),
                changed_gt_1em3=sum(d > 1e-3 for d in differences))
