"""Finite audit of relay52's existing synthetic development grid, CPU only.

The projected board contains only the visible lookup script's proposals that
can affect admission. No engine, training records, corpus, scoring loader or
test-set inputs. Compare the frozen *edit* rules on these projections. Check
rerouted event counts against the historical seven-branch smoke report.
"""
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CUTS = ("drop_primary","drop_backup","drop_first_accepted")
METHODS = ("Card","H1","EWR","R0","R1","RD")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(rel, ref):
    path = ROOT/rel
    raw = path.read_bytes()
    check(path.resolve() == path and sha256(raw).hexdigest() == ref, "changed local artifact")
    return raw


check(__debug__, "ordinary Python required")
SMOKE = json.loads(pinned("relay52/SMOKE.json","d772d29bcd2d0a7d4daaca5c925dccf1b829b5a565b75153e188c4da712f69da"))
pinned("evidence/relay51/bank.json","6666dadcc69404b1c4ad386ee1fcf2adc8f8d0a262bb7a1b2d7daa434d42c379")
for name in ("fixture", "blindcheck", "length_matched", "prepare", "branches"):
    d = "relay52" if name in ("prepare", "branches") else "relay51"
    pinned(d+"/"+name+".py", SMOKE["source"][name+".py"])
pinned("answer56/static.py","70a4cb81e42e2413e7282c88050cca1900033636222f6fd50bb20890ec45a917")
sys.path[:0] = [str(ROOT/"relay52"), str(ROOT/"answer56")]
import prepare
import branches
import static as edits
for module, rel in ((prepare,"relay52/prepare.py"), (branches,"relay52/branches.py"),
                    (edits,"answer56/static.py"), (prepare.b,"relay51/blindcheck.py")):
    check(Path(module.__file__).resolve() == ROOT/rel, "incorrect local dependency")

# Load just the frozen one-wave board function without any runtime imports.
wave = pinned("audit63/one_wave.py","27b4bff6bde70cb9202c3c9426849dbad926d14039cf7ade70a08c20bf2c0e52")
body = [f for f in ast.parse(wave).body if isinstance(f,ast.FunctionDef) and f.name == "_boards"]
check(len(body) == 1, "one-wave edit missing")
scope = dict(s=edits, check=check)
exec(compile(ast.Module(body, type_ignores=[]), "audit63/one_wave.py", "exec"), scope)
one_wave = scope["_boards"]


def file_digest(data):
    return sha256((json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",",":"),
                              allow_nan=False)+"\n").encode()).hexdigest()


def inputs():
    views, routing, keys, _ = prepare.development()
    check(file_digest(views) == SMOKE["manifest"]["views"] and
          file_digest(routing) == SMOKE["manifest"]["routing"] and
          file_digest(keys) == SMOKE["commitment"]["keys_sha256"], "changed synthetic inputs")
    return zip(views, routing, keys, strict=True)


class Lookup:
    """Small exact-code projection specific to the existing three-table fixture."""
    supporting = ()

    def __init__(self, view):
        check(set(view) == {"question","evidence","id"} and len(view["evidence"]) == 16, "visible inputs only")
        self.evidence = tuple(view["evidence"])
        self.question, self.id = view["question"], view["id"]
        person = re.search(r"shipment for ([A-Z][a-z]{5})\?",self.question)[1]
        self.candidates, self.mid, self.end = {}, {}, {}
        for slot, doc in enumerate(self.evidence):
            match = re.search(rf"shipment for {person} was assigned to depot (\w+)\b",doc)
            if match:
                day = int(re.search(r"(\d\d) [A-Z][a-z]+ \d{4}",doc)[1])
                self.candidates[slot] = (day, match[1])
            for source, sink in re.findall(r"Depot (\w+) uses carrier (\w+)\.",doc):
                check(source not in self.mid, "nonunique mediator mapping")
                self.mid[source] = slot, sink
            for source, sink in re.findall(r"Carrier (\w+) delivers to harbor (\w+)\.",doc):
                check(source not in self.end, "nonunique terminal mapping")
                self.end[source] = slot, sink
        check(1 <= len(self.candidates) <= 2, "dispatch coverage")

    def policy_evidence_indices(self, width):
        return [(i,) for i in range(width)]

    @staticmethod
    def sentences(task, hand):
        return task.evidence[hand[0]]

    @staticmethod
    def reader_triggers(evidence, hand, prior, r, wave):
        return list(dict.fromkeys(c["value"] for c in prior if c["wave"] == wave-1 and
                                  c["reader"] != r and c["value"] in evidence[hand[0]]))

    @staticmethod
    def check_card(value, r, doc, question, prior, current, **options):
        if not value:
            return "none", None
        check(value in doc and value not in question, "invalid lookup")
        title = doc.splitlines()[0]
        if any(c["key"] == title and c["value"] == value for c in prior+current):
            return "duplicate_pair", None
        return "posted", dict(reader=r, value=value, key=title)

    def reroute(self, mask):
        """Resolve the latest supported dispatch after ordered source re-admission."""
        sources = {}
        seen = set()
        for r, (date, entry) in self.candidates.items():
            signature = self.evidence[r].splitlines()[0], entry
            if r not in mask and signature not in seen:
                sources[r] = (date, entry)
                seen.add(signature)
        choices = [x for x in sources.values() if x[1] in self.mid]
        if not choices:
            return sources, None
        entry = max(choices)[1]
        m, relay = self.mid[entry]
        t, terminal = self.end[relay]
        return sources, (entry, m, relay, t, terminal)

    def trace(self):
        sources, path = self.reroute(())
        _, m, relay, t, terminal = path
        check(len(set(self.candidates) | {m,t}) == len(self.candidates)+2, "non-distinct readers")
        proposals = [{r:self.candidates.get(r,(None,None))[1] for r in range(16)}, {m:relay}, {t:terminal}]
        layers, prior = [], []
        for w, layer in enumerate(proposals,1):
            reads, additions = [], []
            for r, value in layer.items():
                links = self.reader_triggers(self.evidence,(r,),prior,r,w)
                status, card = self.check_card(value,r,self.evidence[r],self.question,prior,additions)
                if card:
                    additions.append(dict(card, wave=w, share=r))
                reads.append(dict(reader=r, share=r, triggers=links, check=status,
                                  posted=bool(card), card=card, call=dict(text=value)))
            layers.append(dict(wave=w, readers=reads, board_before=prior, board=prior+additions))
            prior = prior+additions
        check(list(sources) == [c["reader"] for c in layers[0]["board"]], "first wave mismatch")
        return path, dict(width=16, share_count=16, waves=layers, problem=self.id)


def events(board, path):
    """Three distinct events. Eligibility permits a different, possibly wrong, depot."""
    x,m,y,t,z = path
    keep = {(c["wave"],c["reader"],c["value"]) for c in board}
    terminal = (3,t,z) in keep
    mid = (2,m,y) in keep
    linked = terminal and mid and any(w == 1 and v == x for w,_,v in keep)
    return terminal, mid, linked


def evaluate(task, pair, tag, path, trace):
    mask = branches.suppress(tag,pair,trace["waves"][0])
    check(len(mask) == 1, "single intervention only")
    initial = trace["waves"][0]["board"]
    assigned = {c["reader"] for c in initial}
    active = mask[0] in assigned
    if active:
        boards = edits.edits(task,task,trace,1,mask[0])
        boards.update(one_wave(task,task,trace,(1,mask[0]),boards))
    else:
        boards = dict.fromkeys(METHODS, trace["waves"][-1]["board"])
    live_sources, result = task.reroute(mask)
    eligible = any(x in task.mid for _,x in live_sources.values())
    correct = result is not None and result[-1] == path[-1]
    check(correct == (result == path), "non-injective lookup")
    readmitted = bool(set(live_sources)-assigned)
    out = Counter(n=1, active=int(active), cuts_primary=int(mask[0] == pair[0]),
                  readmitted=int(readmitted), eligible=int(eligible),
                  eligible_but_wrong=int(eligible and not correct), rerouted_correct=int(correct))
    for method in METHODS:
        board = boards[method]
        sources = {c["reader"] for c in board if c["wave"] == 1}
        allow = method in ("R0","R1","RD")
        check(sources == (set(live_sources) if allow else assigned-set(mask)), "wrong re-admission")
        can_relay = any(task.candidates[r][1] in task.mid for r in sources)
        got = events(board,path)
        # The terminal has exactly one preceding relay. A one-hop rule never
        # rechecks this second edge. Independently derive its expected status.
        expected = (can_relay if method in ("EWR","RD") else True,
                    True if method in ("Card","R0") else can_relay,
                    any(task.candidates[r][1] == path[0] for r in sources))
        check(got == expected, "projected edit and exact source support disagree")
        terminal, mid, linked = got
        out[method+"_error"] = int(terminal != correct)
        out[method+"_orphan"] = int(terminal and not mid)
        out[method+"_linked"] = int(linked)
    for a,b in (("H1","EWR"),("R1","RD")):
        out[b+"_depth_gain"] = out[a+"_error"] - out[b+"_error"]
        out[b+"_link_delta"] = out[b+"_linked"] - out[a+"_linked"]
        out[b+"_link_disagree"] = abs(out[b+"_link_delta"])
    out["RD_board_changed"] = int(boards["R1"] != boards["RD"])
    out["readmitted_and_RD_depth_diff"] = int(readmitted and boards["R1"] != boards["RD"])
    out["readmitted_and_R0_RD_diff"] = int(readmitted and boards["R0"] != boards["RD"])
    out["R1_link_gain"] = out["R1_linked"] - out["H1_linked"]
    return out


def components(resources):
    """Merge cases sharing either printed lookup table, even across table pairs."""
    groups = []
    for assets in resources.values():
        combined = set(assets)
        rest = []
        for group in groups:
            if combined.intersection(group):
                combined.update(group)
            else:
                rest.append(group)
        groups = rest+[combined]
    return len(groups)


def weights(cells, metric):
    """Two descriptive finite-grid summaries. Neither is an inferential estimate."""
    pooled = Fraction(sum(t[metric] for t in cells.values()), sum(t["n"] for t in cells.values()))
    macro = sum(Fraction(t[metric],t["n"]) for t in cells.values()) / len(cells)
    return dict(per_rendering=str(pooled), per_condition=str(macro))


def audit():
    by = {b:defaultdict(Counter) for b in CUTS}
    support, worlds = {}, defaultdict(Counter)
    views = defaultdict(lambda:defaultdict(set))
    posting = defaultdict(lambda:defaultdict(set))
    dynamic = defaultdict(Counter)
    for view, routing, key in inputs():
        check(view["id"] == routing["id"] == key["id"], "changed assignment")
        task = Lookup(view)
        path, trace = task.trace()
        kind, pair = key["kind"], routing["pair"]
        check(pair == [key["primary"],key["backup"]] and path ==
              (key["entry"],key["mediator"],key["mid"],key["terminal"],key["answer"]), "wrong script")
        m,t = path[1],path[3]
        assets = (task.evidence[m],task.evidence[t])
        world = (path[0],*assets)
        support[world] = assets
        worlds[world][kind] += 1
        visible = file_digest([task.question,task.evidence])
        views[kind][visible].add(pair[0])
        posting[kind][visible].add(trace["waves"][0]["readers"][pair[0]]["posted"])
        for b in branches.BRANCHES:
            mask = branches.suppress(b,pair,trace["waves"][0])
            _, new = task.reroute(mask)
            dynamic[kind][b] += int(new == path)
            if b in CUTS:
                by[b][kind].update(evaluate(task,pair,b,path,trace))
    repeated = next(iter(worlds.values()))
    check(all(counts == repeated for counts in worlds.values()), "unbalanced semantic cases")
    for kind, done in dynamic.items():
        for b,value in done.items():
            archive = SMOKE["counts"][kind][b]
            check(value == archive["terminal_correct"] == archive["linked_all"] == archive["em"]
                  and archive["n"] == by[CUTS[0]][kind]["n"], "historical branch mismatch")
    return dict(synthetic_only=True, model_calls=0, assignments=sum(repeated.values())*len(worlds),
                worlds=len(worlds), variants=dict(repeated), unique_table_pairs=len(set(support.values())),
                shared_table_components=components(support),
                visible={kind:dict(unique=len(group), primary_switch=sum(len(p)>1 for p in group.values()),
                                   primary_active_switch=sum(len(p)>1 for p in posting[kind].values()))
                         for kind,group in views.items()},
                lookup_correct=dynamic, paired_counts=by,
                weighting={b:{name:weights(cells,name) for name in ("EWR_depth_gain","RD_depth_gain")}
                           for b,cells in by.items()})


if __name__ == "__main__":
    check(len(sys.argv) == 1, "no input arguments")
    print(json.dumps(audit(), sort_keys=True, ensure_ascii=False))
