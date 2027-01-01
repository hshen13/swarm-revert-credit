"""Independent verifier fragment. No imports of the training or reward logic."""

def verify_union(arm, rows, tasks, prompts, data):
    scenarios = {key: [] for key in ("D", "H", "P", "G")}
    pending, dimensions = [], {}

    def signature(q, names, cards):
        prefix = prompts.encode(policy_text(q, cards, final=True))
        group = []
        for aliases in names:
            suffix = prompts.tokenizer.encode("ANSWER: " + aliases[0], add_special_tokens=False)
            h = hashlib.sha256(json.dumps([prefix,suffix], separators=(",",":")).encode()).hexdigest()
            dimensions[h] = len(prefix), len(suffix)
            group.append(h)
        check(bool(group), "empty target")
        return group

    for row in rows:
        q, gold = tasks[row["problem"]]
        names = prompts.aliases(gold)
        board = row["waves"][-1]["board"]
        factual = signature(q, names, board)
        for schedule in scenarios.values():
            schedule.append(factual)
        links = {(w["wave"], a["reader"]): a["triggers"] for w in row["waves"] for a in w["readers"]}
        for i in range(len(board)):
            direct = board[:i]+board[i+1:]
            hard, _ = edit(board, links, i, True)
            repair, _ = replay46(row, q, i, False)
            cascade, trace = replay46(row, q, i, True)
            check((repair != cascade) == (len(trace["removed"]) > 1), "bad repair schedule")
            scenarios["D"].append(signature(q, names, direct))
            scenarios["H"].append(signature(q, names, hard))
            scenarios["P"].append(signature(q, names, repair))
            if cascade != repair:
                pending.append(signature(q, names, cascade))
    scenarios["P"].extend(pending)
    positions = {}
    index = {k:[[positions.setdefault(h,len(positions)) for h in g] for g in scenarios[k]]
             for k in ("D", "H", "P", "G")}
    flat = data["union_calls"]
    check(data["union_index"] == index and len(flat) == len(positions), "incorrect scoring union")
    check(digest([flat, index, data["microbatches"]]) == data["union_sha256"], "invalid union fingerprint")
    for h, call in zip(positions, flat, strict=True):
        n, m = dimensions[h]
        fields(call, inputs_sha256=h, prompt_tokens=n, completion_tokens=m)
        check(n > 0 and n+m <= 40960 and len(call["tokens"]) == m > 0 and
              all(math.isfinite(x) and x <= 1e-6 for x in call["tokens"]), "invalid physical likelihood")
    key = {"F-CS":"D", "S":"H", "SHUFFLE":"H", "MATCH":"H",
           "R0":"P", "RD":"P", "F-GS":"G", "F-GP":"G"}[arm]
    check(data["trainer_calls"] == [[flat[i] for i in g] for g in index[key]], "incorrect arm projection")
    return flat
