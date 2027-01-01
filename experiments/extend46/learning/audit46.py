"""Independent stdlib fragment loaded into the pinned verify_train.py during installation."""

BINARY46 = False


def replay46(row, q, i, cascade):
    """Build independently from archived calls, validation code, and original routing."""
    board = row["waves"][-1]["board"]
    positions = {(c["wave"], c["reader"]): n for n, c in enumerate(board)}
    root = board[i]
    cut = root["wave"], root["reader"]
    hands = hands_for(q)
    history, lost, trials, admitted = [], [], [], []
    for layer in row["waves"]:
        new = []
        w = layer["wave"]
        last = [c for c in history if c["wave"] + 1 == w]
        for a in layer["readers"]:
            r = a["reader"]
            slot = w, r
            previous_values = {c["value"] for c in last if c["reader"] != r}
            enabled = w == 1 or bool(previous_values.intersection(a["triggers"]))
            if a["posted"]:
                j = positions[slot]
                if slot == cut or (cascade and w > cut[0] and not enabled):
                    lost.append(j)
                else:
                    new.append(board[j])
            elif (slot > cut and a["check"] in
                  ("duplicate_value", "duplicate_pair", "duplicate_reader_value")):
                status = "trigger_lost"
                if enabled:
                    status, report = card(a["call"]["text"], r, hands[r], q["evidence"], history, new)
                    if status == "posted":
                        new.append(dict(report, wave=w, share=r))
                        admitted.append([w, r])
                trials.append([w, r, status])
        history += new
    return history, dict(removed=lost, inserted=admitted, checked=trials, sha256=digest(history))


def credit46(arm, rows, tasks, scores, prompts, probability):
    fields(scores, arm=arm, binary_policy=BINARY46, trajectory_sha256=digest(rows))
    counts = Counter()
    edits = iter(scores["edits"])
    factual, baseline, raw, corrected = {}, {}, {}, {}
    pending = []
    binary_tasks = {p for p, (_, gold) in tasks.items() if BINARY46 and len(gold) == 1
                    and norm(gold[0]) in ("yes", "no")}
    counts["binary_questions"] = len({r["problem"] for r in rows} & binary_tasks)
    for row in rows:
        p, ep = row["problem"], row["episode"]
        q, gold = tasks[p]
        groups = prompts.aliases(gold)
        board = row["waves"][-1]["board"]
        position = int(p not in binary_tasks)
        factual[ep] = probability(q, groups, board)
        baseline[ep] = factual[ep][position]
        counts.update(rollouts=1, posted=len(board), empty=int(not board),
                      zero_level=int(baseline[ep] == 0))
        if p in binary_tasks:
            counts.update(binary_rollouts=1, binary_gated_zero=int(factual[ep][1] == 0),
                          binary_nonzero=int(baseline[ep] != 0))
        if arm in ("F-GS", "F-GP"):
            continue
        triggers_by_slot = {(wave["wave"], w["reader"]): w["triggers"]
                            for wave in row["waves"] for w in wave["readers"]}
        for i, c in enumerate(board):
            action = ep, c["wave"], c["reader"]
            reduced, shared = edit(board, triggers_by_slot, i, arm != "F-CS")
            recorded = next(edits)
            if arm in ("R0", "RD"):
                cone = [j for j, b in enumerate(board) if b not in reduced]
                reduced, t0 = replay46(row, q, i, False)
                recursive, td = replay46(row, q, i, True)
                check(set(td["removed"]) <= set(cone) and t0["removed"] == [i],
                      "deleted a post outside original dependency cone")
                fields(recorded, trace=dict(r0=t0, rd=td, cone=cone))
                changed = len(td["removed"]) > 1
                check((recursive != reduced) == changed, "edit without a lost descendant")
                counts.update(cascades=int(len(cone) > 1), lost_descendants=len(td["removed"]) - 1,
                              saved_descendants=len(cone) - len(td["removed"]),
                              full_rescues=int(len(cone) > 1 and not changed),
                              r0_insertions=len(t0["inserted"]), rd_insertions=len(td["inserted"]),
                              r0_repaired=int(bool(t0["inserted"])), rd_repaired=int(bool(td["inserted"])),
                              r0_candidates=len(t0["checked"]), rd_candidates=len(td["checked"]),
                              corrections=int(changed))
                if changed:
                    pending.append((action, q, groups, position, recursive, recorded))
                else:
                    fields(recorded, correction=None)
            values = probability(q, groups, reduced)
            fields(recorded, episode=ep, wave=c["wave"], reader=c["reader"],
                   scores=values, shared_children=shared)
            raw[action] = baseline[ep] - values[position]
    same(scores["factual"], factual, "incorrect factual probability")
    check(next(edits, None) is None, "unexpected extra edit")
    for action, q, groups, pos, recursive, record in pending:
        new = probability(q, groups, recursive)
        fields(record, correction=new)
        a = raw[action]
        b = corrected[action] = baseline[action[0]] - new[pos]
        counts.update(different=int(a != b), changed_gt_1em6=int(abs(a - b) > 1e-6),
                      changed_gt_1em3=int(abs(a - b) > 1e-3), sign_reversals=int(a * b < 0),
                      gained_nonzero=int(a == 0 and b != 0), lost_nonzero=int(a != 0 and b == 0),
                      absolute_correction=abs(a - b), signed_correction=b - a)

    expected = {}
    for row in rows:
        ep, p = row["episode"], row["problem"]
        level = baseline[ep]
        calls = [(wave["wave"], w) for wave in row["waves"] for w in wave["readers"]]
        posted = [(ep, t, w["reader"]) for t, w in calls if w["posted"]]
        assigned = {}
        if arm in ("F-GS", "F-GP"):
            peers = [baseline[x["episode"]] for x in rows if x["problem"] == p and x["episode"] != ep]
            check(len(peers) == 3, "rollout count")
            group = level - math.fsum(peers) / 3
            assigned = dict.fromkeys(posted, group)
        elif arm == "MATCH":
            gold = set(map(norm, tasks[p][1]))
            assigned = {(ep, c["wave"], c["reader"]): float(norm(c["value"]) in gold)
                        for c in row["waves"][-1]["board"]}
            counts.update(matching_posts=int(sum(assigned.values())))
        elif arm == "SHUFFLE":
            seeds = [w["call"]["seed"] for t, w in calls if w["posted"]]
            order = sorted((digest(["shuffle46", ep, seed, j]), j) for j, seed in enumerate(seeds))
            n = len(posted)
            for i, (_, destination) in enumerate(order):
                src = order[(i + 1) % n][1]
                check(src != destination or n == 1, "fixed shuffle point")
                assigned[posted[destination]] = raw[posted[src]]
            same(sorted(assigned.values()), sorted(raw[k] for k in posted), "shuffle changed multiset")
            counts.update(shuffled_post_count=n if n > 1 else 0, singleton_rollouts=int(n == 1),
                          changed_assignments=sum(assigned[k] != raw[k] for k in posted))
        else:
            assigned = {k: corrected[k] if arm == "RD" and k in corrected else raw[k] for k in posted}
        for t, w in calls:
            weight = assigned[ep, t, w["reader"]] if w["posted"] else group if arm == "F-GS" else 0.
            add_expected(expected, row, w["call"], weight)
            counts.update(reader_calls=1, weighted_readers=int(weight != 0),
                          binary_weighted_readers=int(weight != 0 and p in binary_tasks))
        outcome = float(row["em"] and (p in binary_tasks or norm(row["answer"]) in
                        {norm(c["value"]) for c in row["waves"][-1]["board"]}))
        actions = answers(row)
        for i, c in enumerate(actions):
            add_expected(expected, row, c, outcome - level if i == len(actions) - 1 else 0.)
        counts.update(weighted_answers=int(outcome != level))
    return expected, dict(edits=len(raw), diagnostics=dict(counts))
