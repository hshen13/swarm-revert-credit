"""Two-hop information relay. The model has access only to a Query's text."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import task as t

ROLES = ("router", "clerk", "answerer")
LETTERS = dict(zip(ROLES, ("LR", "MN", "WXYZ"), strict=True))
SOURCES = ("sole", "alternate")
EDITS = ("full", "card", "ewr", "any", "rerun")
SYSTEM = ("Use only the information in this message. Reply with the single requested "
          "capital letter, without punctuation or explanation.")


def fmt(xs):
    return "(" + ", ".join(map(str, xs)) + ")"


@dataclass(frozen=True)
class Query:
    role: str
    text: str
    rule: str  # Offline rule policy derived from the visible text, never serialized to inference.

    @property
    def key(self):
        return t.stable(("relay", self.role, SYSTEM, self.text))

    def read(self, answers):
        result = answers[self.key].strip()
        letters = LETTERS[self.role]
        return letters.index(result) if len(result) == 1 and result in letters else None


def router(stock, side, rows):
    return Query("router",
        f"Public inventory: {fmt(stock)}\n"
        f"You route orders for {side}. Issue the ticket for the current order.\n"
        f"Ticket L: {rows[0]}\nTicket R: {rows[1]}\nReturn L or R.",
        "LR"[rows.index("current")])


def route(w, s):
    obs = t.private_inputs(w, s)["router"]
    return router(w.stock, obs["side"], tuple(row["order"] for row in obs["records"]))


def ticket(post):
    index = int(post.token[-1])
    return ("Red", "Blue")[index] if post.origin == "second" else "LR"[index]


def clerk(stock, side, ledger, posts):
    if not posts:
        return None
    notes = ", ".join(map(ticket, posts))
    mapping = (("L", "Red"), ("R", "Blue"))
    def describe(v):
        x, y = mapping[ledger.index(v)]
        return f"ticket {x} or {y} gives {fmt(v)}"
    m, n = sorted(ledger)
    return Query("clerk",
        f"Public inventory: {fmt(stock)}\n"
        f"You read the private table for {side}. Each row accepts either of two ticket names.\n"
        f"Row M: {describe(m)}\nRow N: {describe(n)}\n"
        f"Received tickets: {notes}\n"
        "Select the row matching the received ticket(s). Return M or N.",
        "M" if ticket(posts[0]) in mapping[ledger.index(m)] else "N")


def menu(stock, ledgers):
    # The order uses only the unordered candidate set and public stock.
    pairs = product(*map(sorted, ledgers))
    return tuple(sorted(pairs, key=lambda pair:t.stable(("candidate", stock, pair))))


def answerer(stock, choices, board):
    posts, reports = board
    content = {r.side:r.valuation for r in reports}
    lines = [f"Public inventory: {fmt(stock)}",
             "Find the order matching the value reports on the board.",
             "A and B each have a value triple. Ticket names alone do not specify values.",
             "If a report is missing, choose one order consistent with all available reports.",
             "Board:"]
    for side, key in enumerate(t.SIDES):
        names = ", ".join(ticket(p) for p in posts if p.side == side)
        values = fmt(content[side]) if side in content else "missing"
        lines.append(f"{key} tickets: {names or 'none'} | {key} values: {values}")
    lines.append("Possible orders:")
    for letter, (a,b) in zip("WXYZ", choices, strict=True):
        lines.append(f"{letter}: A = {fmt(a)} | B = {fmt(b)}")
    lines.append("Return W, X, Y or Z.")
    compatible = next(c for c,pair in zip("WXYZ", choices, strict=True)
                      if all(pair[s]==v for s,v in content.items()))
    return Query("answerer", "\n".join(lines), compatible)


def remember(bank, q):
    t.check(bank.setdefault(q.key,q) == q, "visible query has inconsistent rule")
    return q.key


def upstream(worlds):
    """Cover every private query, independent of observed model actions."""
    bank = {r:{} for r in ROLES[:2]}
    for w in worlds:
        for side,key in enumerate(t.SIDES):
            remember(bank["router"], route(w, side))
            for slot in (0,1):
                posts = t.routes(side, slot, "alternate")
                for visible in (posts[:1], posts[1:], posts):
                    remember(bank["clerk"], clerk(w.stock, key, w.ledgers[side], visible))
    return bank


def dispatch(w, s, posts, predictions):
    q = clerk(w.stock, t.SIDES[s], w.ledgers[s], posts)
    index = q.read(predictions) if q else None
    if index is None:
        return None
    return t.Report(s, sorted(w.ledgers[s])[index], tuple(p.author for p in posts))


def execute(w, posts, predictions):
    reports = []
    for s in range(2):
        report = dispatch(w, s, tuple(p for p in posts if p.side == s), predictions)
        if report:
            reports.append(report)
    return posts, tuple(reports)


def delete_replay(w, raw, removed, predictions):
    """Reissue clerk requests from surviving local posts. Never consult a factual report."""
    return execute(w, t.accept(p for p in raw if p.author != removed), predictions)


def readout(w, board):
    return answerer(w.stock, menu(w.stock,w.ledgers), board)


def values_only(w, a, b):
    return readout(w, ((), tuple(t.Report(s,v,()) for s,v in enumerate((a,b)) if v)))


def pair(w, s, mode, predictions):
    actions = [route(w,i).read(predictions) for i in range(2)]
    raw = tuple(p for i,index in enumerate(actions) if index is not None
                for p in t.routes(i,index, mode if i == s else "sole"))
    removed = t.SIDES[s]+"-main"
    full = execute(w,t.accept(raw),predictions)
    views = {"full":full}
    for method in ("card","ewr","any"):
        views[method] = t.edit(full,removed,method) if actions[s] is not None else full
    views["rerun"] = delete_replay(w,raw,removed,predictions)
    return views

def downstream(worlds, predictions):
    bank = {}
    for w in worlds:
        for s, mode in product(range(2), SOURCES):
            for board in pair(w,s,mode,predictions).values():
                remember(bank, readout(w,board))
        # Cross every ticket pair (including missing) through the actual clerk.
        # Independently cover all report combinations without relying on any clerk.
        for i,j in product((0,1,None),repeat=2):
            posts = tuple(p for s,k in enumerate((i,j)) if k is not None
                          for p in t.routes(s,k,"sole"))
            remember(bank, readout(w,execute(w,posts,predictions)))
            a,b = (w.ledgers[s][k] if k is not None else None for s,k in enumerate((i,j)))
            remember(bank, values_only(w,a,b))
    return bank


def strata(worlds):
    """Exact conditional support of targets, not measured model performance."""
    by_stock = defaultdict(list)
    for w in worlds:
        by_stock[w.stock].append(w)
    limits = {}
    for stock, block in by_stock.items():
        t.check(len(block)==len(set(block))==16,"incomplete worlds")
        t.check(len({menu(stock,w.ledgers) for w in block})==1,"menu order leak")
        observations = defaultdict(lambda:defaultdict(Counter))
        for w in block:
            choices = menu(stock,w.ledgers)
            i,j = w.route
            A,B = w.ledgers
            target = choices.index((A[i],B[j]))
            evidence = {
                "menu":(), "slots":w.route, "ledgers":w.ledgers,
                "missing_A_router":(j,A,B), "missing_B_router":(i,A,B),
                "missing_A_table":(i,j,B), "missing_B_table":(i,j,A),
                "A_report_only":values_only(w,A[i],None).text,
                "B_report_only":values_only(w,None,B[j]).text,
                "both_reports":values_only(w,A[i],B[j]).text,
            }
            for key,value in evidence.items():
                observations[key][value][target] += 1
        for key,groups in observations.items():
            n = 4 if key in ("menu","slots","ledgers") else 1 if key=="both_reports" else 2
            for counts in groups.values():
                t.check(len(counts)==n and len(set(counts.values()))==1, "leak in "+key)
            limits[key] = 1/n
    return limits


def exact(predictions, q, index):
    return int(q.read(predictions)==index)


def one_world(w, predictions):
    """Open target only for scoring. Every malformed message remains in the denominator."""
    target = t.truth(w)
    choices = menu(w.stock,w.ledgers)
    index = choices.index(target)
    t.check(len({t.solve(w.stock,*c)[0] for c in choices})==4 and
            t.gold(w)==t.solve(w.stock,*choices[index])[0], "ambiguous underlying split")
    results = {}
    for s,key in enumerate(t.SIDES):
        action = route(w,s).read(predictions)
        results["router_"+key] = int(action == w.route[s])
        results["bad_router_"+key] = int(action is None)
        posts = t.routes(s,w.route[s],"alternate")
        for name,visible in (("primary",posts[:1]),("backup",posts[1:]),("both",posts)):
            report = dispatch(w,s,visible,predictions)
            results["clerk_"+key+"_"+name] = int(report is not None and report.valuation==target[s])
            results["bad_clerk_"+key+"_"+name] = int(report is None)
    for name,flips in (("both",(0,0)),("empty",(None,None)),("A_only",(0,None)),
                       ("B_only",(None,0)),("wrong_A",(1,0)),("wrong_B",(0,1)),
                       ("wrong_both",(1,1))):
        slots = [None if f is None else (w.route[s]^f) for s,f in enumerate(flips)]
        vals = [None if k is None else w.ledgers[s][k] for s,k in enumerate(slots)]
        raw = tuple(p for s,k in enumerate(slots) if k is not None for p in t.routes(s,k,"sole"))
        via_clerk = readout(w,execute(w,raw,predictions))
        direct = values_only(w,*vals)
        for prefix,q in (("ticket_",via_clerk),("report_",direct)):
            results[prefix+name] = exact(predictions,q,index)
            results["bad_"+prefix+name] = int(q.read(predictions) is None)
    return results


def one_pair(w, s, mode, predictions):
    index = menu(w.stock,w.ledgers).index(t.truth(w))
    boards = pair(w,s,mode,predictions)
    queries = {k:readout(w,b) for k,b in boards.items()}
    outcomes = {k:q.read(predictions) for k,q in queries.items()}
    result = {k:int(v==index) for k,v in outcomes.items()}
    result.update({"bad_"+k:int(v is None) for k,v in outcomes.items()})
    result["removed"] = int(any(p.side==s for p in boards["full"][0]))
    def val(method):
        return next((r.valuation for r in boards[method][1] if r.side==s),None)
    result["child_present"] = int(val("full") is not None)
    result["child_changed"] = int(val("full")!=val("rerun"))
    result["child_after"] = int(val("rerun") is not None)
    result["true_credit"] = result["full"]-result["rerun"]
    result["gain"] = int(result["true_credit"] == 1)
    result["harm"] = int(result["true_credit"] == -1)
    for method in ("card","ewr","any"):
        result[method+"_credit"] = result["full"]-result[method]
        err = result[method+"_credit"]-result["true_credit"]
        result[method+"_mse"] = err*err
        result[method+"_answer_disagreement"] = int(outcomes[method]!=outcomes["rerun"])
        result[method+"_board_disagreement"] = int(queries[method].text!=queries["rerun"].text)
    result["card_minus_ewr_mse"] = result["card_mse"]-result["ewr_mse"]
    result["any_minus_ewr_mse"] = result["any_mse"]-result["ewr_mse"]
    return result


def grouped(rows):
    keys = sorted(rows[0])
    t.check(all(sorted(x)==keys for x in rows),"missing score")
    sums = {k:sum(r[k] for r in rows) for k in keys}
    return {"n":len(rows),"sum":sums,"mean":{k:v/len(rows) for k,v in sums.items()}}


def summarize(worlds, predictions):
    blocks = defaultdict(list)
    for w in worlds:
        blocks[w.stock].append(w)
    per_block = []
    totals = defaultdict(list)
    for block in blocks.values():
        local = {"controls":[one_world(w,predictions) for w in block]}
        for mode in SOURCES:
            local[mode] = [one_pair(w,s,mode,predictions) for w in block for s in (0,1)]
        keys = ("full","rerun","true_credit","card_mse","ewr_mse","any_mse","card_minus_ewr_mse")
        local["sole_minus_alternate"] = [
            {k:a[k]-b[k] for k in keys} for a,b in zip(local["sole"],local["alternate"],strict=True)]
        for k,rows in local.items():
            totals[k].extend(rows)
        per_block.append({k:grouped(rows)["sum"] for k,rows in local.items()})
    return {"role_and_edit_scores":{k:grouped(v) for k,v in totals.items()},
            "block_sums":per_block,
            "structural_bounds":strata(worlds),
            "units_per_block":{"controls":16,"sole":32,"alternate":32,"sole_minus_alternate":32}}

