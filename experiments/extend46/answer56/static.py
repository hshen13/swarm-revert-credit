"""Label-blind A13 final-board edits. No decoding, scoring, or external I/O.

Only the intact, triggered, value-only A13 trajectory is admissible. The
source is a (one-based wave, zero-based reader) action, not a value, a
reader across all waves, or a board offset. The caller authenticates the
trajectory, task input and frozen runtime. Pass native A13 augmented with
ours_v4.check_card, or the pinned CPU fixture's API.
"""

RULES = ("Card", "EWR", "Repair", "R0", "RD")
DUPLICATE = frozenset(("duplicate_pair", "duplicate_value", "duplicate_reader_value"))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _key(c):
    return c["wave"], c["reader"]


def _inventory(original, wave, slot):
    width = original["share_count"]
    _require(type(width) is int and width > 0 and width == original["width"] and
             type(wave) is int and wave > 0 and type(slot) is int and 0 <= slot < width,
             "invalid source coordinates or width")
    waves = original["waves"]
    _require(waves and not waves[0]["board_before"], "require intact empty start")
    prior, writes = [], {}
    for w, layer in enumerate(waves, 1):
        _require(layer["wave"] == w and layer["board_before"] == prior, "changed prefix")
        last = -1
        for write in layer["readers"]:
            r = write["reader"]
            _require(type(r) is int and last < r < width and write["share"] == r and
                     write["posted"] is (write["check"] == "posted"), "invalid write order or status")
            last = r
            writes[w, r] = write
            if write["posted"]:
                prior.append(dict(write["card"], wave=w, share=r))
        _require(layer["board"] == prior, "post and cumulative board disagree")
    return prior, writes


def _admit(api, task, numbered, write, prior, current):
    return api.check_card(write["call"]["text"], write["reader"], numbered[write["share"]],
                          task.question, prior, current, value_only=True, reject_duplicate_value=True)[:2]


def _inputs(api, item, original):
    # Never inspect raw answers, support IDs, reward, or answerer output.
    task = item.policy_input() if hasattr(item, "policy_input") else item
    _require(task.id == original["problem"] and not task.supporting, "wrong item or support hints")
    width = original["share_count"]
    hands = task.policy_evidence_indices(width)
    _require(len(hands) == width, "wrong allocation")
    numbered = [api.sentences(task, hand) for hand in hands]
    for layer in original["waves"]:
        w, prior, current = layer["wave"], layer["board_before"], []
        for write in layer["readers"]:
            r = write["reader"]
            links = api.reader_triggers(task.evidence, hands[r], prior, r, w)
            _require((w == 1 or links) and links == write["triggers"], "changed factual routing")
            status, card = _admit(api, task, numbered, write, prior, current)
            _require(status == write["check"] and card == write["card"], "changed factual proposal")
            if status == "posted":
                current.append(dict(card, wave=w, share=r))
    return task, numbered


def _parents(board, w, r, links):
    # Match recorded strings exactly. Normalization belongs to factual
    # trigger generation and duplicate checks, not the frozen edge relation.
    return {_key(c) for c in board if c["wave"] == w - 1 and
            c["reader"] != r and c["value"] in links}


def _cone(board, writes, root):
    removed, shared = {root}, set()
    for child in map(_key, board):
        if child[0] <= root[0]:
            continue
        parents = _parents(board, *child, writes[child]["triggers"])
        _require(parents, "missing factual parent")
        if parents & removed:
            (removed if parents <= removed else shared).add(child)
    return removed, shared


def edits(api, item, original, wave, slot):
    """Return independent ordered lists for each static counterfactual.

    Card deletes one post. EWR drops its original exclusive descendants.
    Historical Repair fixes that deletion set *before* trying duplicates.
    R0 keeps every non-root accepted post. RD checks accepted descendants
    against the evolving previous wave. All three re-admission rules replay
    only later rejected duplicates using the frozen A13 admission routine.
    """
    root = wave, slot
    board, writes = _inventory(original, wave, slot)
    accepted = {_key(c): c for c in board}
    _require(root in accepted, "cannot suppress an unposted action")
    task, numbered = _inputs(api, item, original)
    gone, _ = _cone(board, writes, root)

    def replay(rule):
        result = []
        for layer in original["waves"]:
            w, current = layer["wave"], []
            for write in layer["readers"]:
                r = write["reader"]
                action = w, r
                if action == root:
                    continue
                valid = w == 1 or bool(_parents(result, w, r, write["triggers"]))
                if action in accepted:
                    if rule == "Repair" and action in gone:
                        continue
                    if rule == "RD" and w > wave and not valid:
                        continue
                    current.append(accepted[action])
                elif action > root and write["check"] in DUPLICATE and valid:
                    status, card = _admit(api, task, numbered, write, result, current)
                    if status == "posted":
                        current.append(dict(card, share=r, wave=w))
            result.extend(current)
        return result

    boards = dict(Card=[c for a,c in accepted.items() if a != root],
                  EWR=[c for a,c in accepted.items() if a not in gone],
                  Repair=replay("Repair"), R0=replay("R0"), RD=replay("RD"))
    return {rule: [c.copy() for c in cards] for rule, cards in boards.items()}


def structure(original, wave, slot, boards):
    """Summarize a posted source from edits() without reading the item again.

    A source may affect several children. Resolve their overlapping flags
    once per source, in this order: timely, self_only, late, exclusive,
    shared, other. Compare RD insertions to the exact recorded triggers
    of *each* EWR-deleted descendant, as in audit53. These are structural
    categories, not claims about the answer or regenerated trajectories.
    """
    root = wave, slot
    board, writes = _inventory(original, wave, slot)
    accepted = {_key(c): c for c in board}
    _require(root in accepted and set(boards) == set(RULES), "wrong source or edit inventory")
    gone, shared = _cone(board, writes, root)
    _require(boards["Card"] == [c for c in board if _key(c) != root] and
             boards["EWR"] == [c for c in board if _key(c) not in gone], "wrong factual cut")
    rd = boards["RD"]
    keys = [_key(c) for c in rd]
    _require(keys == sorted(set(keys)) and root not in keys and
             all(c in rd for c in boards["EWR"]), "invalid recursive survivors")
    inserted = []
    for c in rd:
        action = _key(c)
        if action in accepted:
            _require(c == accepted[action], "changed recursive survivor")
        else:
            _require(action > root and action in writes and writes[action]["check"] in DUPLICATE,
                     "unrecorded substitute")
            inserted.append(c)

    lost = gone - {root}
    flags = set()
    for child in lost:
        w, r = child
        links = writes[child]["triggers"]
        exact = [c for c in inserted if c["value"] in links]
        ontime = [c for c in exact if c["wave"] == w - 1]
        rescued = child in keys
        _require(rescued == bool(_parents(rd, w, r, links)), "invalid descendant retention")
        if any(c["reader"] != r for c in ontime):
            flags.add("timely")
        elif not rescued and ontime:
            flags.add("self_only")
        elif not rescued and exact and all(c["wave"] >= w for c in exact):
            flags.add("late")
    for flag in ("timely", "self_only", "late"):
        if flag in flags:
            return flag
    if lost:
        return "exclusive"   # Other cascades, including unmatched substitutes.
    return "shared" if shared else "other"


def classify(api, item, original, wave, slot):
    """Return one answer55.errors.STRUCTURE name, including uncalled actions."""
    board, _ = _inventory(original, wave, slot)
    if (wave, slot) not in map(_key, board):
        return "no_root"
    return structure(original, wave, slot, edits(api, item, original, wave, slot))
