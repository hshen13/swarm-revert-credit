"""Training-only interventions. No calls to generate(), no policy or RNG mutation."""
from collections import defaultdict
from hashlib import sha256
import json

from .ours_a21 import cone
from .ours_a21_response import board_queries, final_board_request, probabilities, sync_query
from .ours_a22 import answerer_actions
from .ours_a24 import partition
from .ours_v3 import source, read
from .ours_v4 import check_card, sentences
from .runtime import write_json
from .scoring import qa_normalize

# Set once by install.py in a new dataset-specific worker tree.
BINARY = False
DUPLICATE = frozenset(("duplicate_pair", "duplicate_value", "duplicate_reader_value"))
PAIR = ("R0", "RD")
GROUP = ("F-GS", "F-GP")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def key(c):
    return c["wave"], c["reader"]


def reconstruct(task, numbered, row, root, recursive):
    """Replay actual writes without regeneration. A link is an exact recorded string."""
    waves = row["waves"]
    board = waves[-1]["board"]
    target = key(board[root])
    accepted = {key(c): (i, c) for i, c in enumerate(board)}
    result, checked, additions, removed = [], [], [], [root]
    for layer in waves:
        wave, current = layer["wave"], []
        for write in layer["readers"]:
            reader = write["reader"]
            slot = wave, reader
            if slot == target:
                continue
            candidate = slot > target and write["check"] in DUPLICATE
            if slot not in accepted and not candidate:
                continue
            valid = wave == 1 or any(
                c["wave"] == wave - 1 and c["reader"] != reader and c["value"] in write["triggers"]
                for c in result)
            if slot in accepted:
                index, original = accepted[slot]
                if recursive and wave > target[0] and not valid:
                    removed.append(index)
                else:
                    current.append(original)
                continue
            if not valid:
                checked.append([wave, reader, "trigger_lost"])
                continue
            status, card, _, _ = check_card(
                write["call"]["text"], reader, numbered[write["share"]], task.question, result,
                current, value_only=True, reject_duplicate_value=True)
            checked.append([wave, reader, status])
            if status == "posted":
                current.append(dict(card, share=write["share"], wave=wave))
                additions.append([wave, reader])
        result.extend(current)
    require([c for c in result if key(c) in accepted] == [
        c for i, c in enumerate(board) if i not in removed], "changed original posts or order")
    return result, dict(removed=removed, checked=checked, inserted=additions, sha256=digest(result))


def paired_queries(tokenizer, rows, items):
    queries, factual, edits, shared = [], {}, {}, {}
    traces, corrections, pending = {}, {}, []

    def enqueue(item, row, cards):
        actions, selection = sync_query(tokenizer, item, final_board_request(item, row, cards),
                                        cards, len(queries))
        queries.append(actions)
        return selection

    for row in rows:
        ep = row["episode"]
        item = items[row["problem"]]
        task = item.policy_input()
        require(not task.supporting and ep not in factual, "hints or repeated episode")
        numbered = [sentences(task, h) for h in task.policy_evidence_indices(row["share_count"])]
        waves = row["waves"]
        board = waves[-1]["board"]
        writes = {(w["wave"], s["reader"]): s for w in waves for s in w["readers"]}
        require(not waves[0]["board_before"] and list(writes) == sorted(writes)
                and len(writes) == sum(len(w["readers"]) for w in waves)
                and all(s["share"] == s["reader"] and s["posted"] == (s["check"] == "posted")
                        for s in writes.values())
                and [key(c) for c in board] == [k for k, s in writes.items() if s["posted"]],
                "inconsistent post inventory")
        factual[ep] = enqueue(item, row, board)
        for i, original in enumerate(board):
            action = (ep, *key(original))
            gone, shared[action] = cone(board, writes, i)
            zero, a = reconstruct(task, numbered, row, i, False)
            if len(gone) > 1:
                recursive, b = reconstruct(task, numbered, row, i, True)
            else:
                recursive, b = zero, a
            require(set(b["removed"]) <= gone and a["removed"] == [i], "non-descendant removed")
            require((zero != recursive) == (len(b["removed"]) > 1), "unjustified correction")
            traces[action] = dict(r0=a, rd=b, cone=sorted(gone))
            edits[action] = enqueue(item, row, zero)
            if len(b["removed"]) > 1:
                pending.append((action, item, row, recursive))
    # Identical schedule for both arms on the same trajectories. The R0 loss
    # never consumes the diagnostic RD scores. Unchanged boards reuse one score.
    for action, item, row, cards in pending:
        corrections[action] = enqueue(item, row, cards)
    return queries, factual, edits, shared, traces, corrections


def score(arm, tokenizer, trainer, rows, items, export, folder):
    from .ours_a25_train import score_board_queries
    path = folder / "scores.json"
    if path.is_file():
        cached = read(path)
        require(cached["arm"] == arm and cached["binary_policy"] == BINARY and
                cached["trajectory_sha256"] == digest(rows), "stale score cache")
        return cached
    if arm in PAIR:
        queries, boards, edits, shared, traces, extra = paired_queries(tokenizer, rows, items)
    else:
        queries, boards, edits, shared = board_queries(
            tokenizer, rows, items, include_empty_factual=True, include_edits=arm not in GROUP,
            card_only=arm == "F-CS")
        traces, extra = {}, {}
    scored = score_board_queries(trainer, export, queries, folder)
    logs = scored["log_scores"]
    require(len(queries) == len(logs), "incomplete score table")
    result = dict(arm=arm, binary_policy=BINARY, trajectory_sha256=digest(rows),
                  factual={ep: probabilities(logs, b) for ep, b in boards.items()},
                  edits=[], scoring=scored)
    for slot, selection in edits.items():
        edit = dict(episode=slot[0], wave=slot[1], reader=slot[2], scores=probabilities(logs, selection),
                    shared_children=sorted(shared[slot]))
        if slot in traces:
            edit.update(trace=traces[slot], correction=probabilities(logs, extra[slot]) if slot in extra else None)
        result["edits"].append(edit)
    write_json(path, result)
    return result


def shuffle_order(row, posted):
    """Cycle in a predeclared hash order. No random state and no label access."""
    n = len(posted)
    indices = sorted(range(n), key=lambda i: digest(
        ["shuffle46", row["episode"], posted[i][1]["call"]["seed"], i]))
    source = list(range(n))
    for left, right in zip(indices, indices[1:] + indices[:1], strict=True):
        source[left] = right
    require(sorted(source) == list(range(n)) and (n < 2 or all(i != k for i, k in enumerate(source))),
            "permutation failed")
    return source


def advantages(arm, rows, items, scored):
    from .ours_a25_train import group_advantages
    require(arm in PAIR + GROUP + ("S", "F-CS", "MATCH", "SHUFFLE"), "unknown intervention")
    binary = {p: BINARY and len(item.answers) == 1 and qa_normalize(item.answers[0]) in {"yes", "no"}
              for p, item in items.items()}
    factual = {row["episode"]: [scored["factual"][row["episode"]][0 if binary[row["problem"]] else 1]]
               for row in rows}
    groups = group_advantages(rows, factual, 0) if arm in GROUP else None
    edits = {(e["episode"], e["wave"], e["reader"]): e for e in scored["edits"]}
    weights = defaultdict(list)
    for row in rows:
        ep, p = row["episode"], row["problem"]
        level = factual[ep][0]
        calls = [(w["wave"], x) for w in row["waves"] for x in w["readers"]]
        posted = [(w, x) for w, x in calls if x["posted"]]
        values = []
        for w, write in posted:
            if arm in GROUP:
                weight = groups[ep]
            elif arm == "MATCH":
                weight = float(qa_normalize(write["card"]["value"]) in
                               {qa_normalize(a) for a in items[p].answers})
            else:
                e = edits[ep, w, write["reader"]]
                selection = e["correction"] if arm == "RD" and e["correction"] is not None else e["scores"]
                weight = level - selection[0 if binary[p] else 1]
            values.append(weight)
        if arm == "SHUFFLE":
            values = [values[k] for k in shuffle_order(row, posted)]
        observed = iter(values)
        for w, write in calls:
            weight = next(observed) if write["posted"] else (groups[ep] if arm == "F-GS" else 0.)
            weights[p].append((write["call"], weight))
        require(next(observed, None) is None, "missing reader")
        if binary[p]:
            weights[p].extend((call, float(row["em"]) - level if w is row["waves"][-1] else 0.)
                              for w in row["waves"] for call in w.get("answerer_samples", ()))
        else:
            weights[p].extend(answerer_actions(row, items[p].answers, level))
    return weights


def prepare_credit(arm, tokenizer, trainer, rows, items, export, folder, *, card_only=False):
    require(card_only == (arm == "F-CS"), "inconsistent edit settings")
    scored = score(arm, tokenizer, trainer, rows, items, export, folder)
    weights = advantages(arm, rows, items, scored)
    outputs, _ = partition(rows, [action for task in weights.values() for action in task])
    path = folder / "advantages.json"
    write_json(path, {"outputs": outputs})
    rule = "s_sync_except_binary" if BINARY else "s_sync"
    return weights, {"gpu_seconds": scored["scoring"]["gpu_seconds"], "scores": source(folder / "scores.json"),
                     "advantages": source(path), "reader_score": "match" if arm == "MATCH" else rule,
                     "answerer_score": rule, "reader_credit": arm}
