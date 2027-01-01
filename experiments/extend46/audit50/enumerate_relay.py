"""Exhaustive symbolic three-hop relay. No model imports, documents, questions or labels."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
import json
from pathlib import Path

CODES = tuple(range(3))
MAPS = tuple(permutations(CODES))
KINDS = ("exclusive", "same_title", "distinct_titles", "misleading", "unrelated")
ORDERS = {"primary_first": ("p","b"), "backup_first": ("b","p")}
U = 3  # Outside the domain of the first table.


def worlds(kind):
    for i, p, q in product(CODES, MAPS, MAPS):
        js = {"exclusive": (None,), "same_title": (i,), "distinct_titles": (i,),
              "misleading": tuple(x for x in CODES if x != i),
              "unrelated": (U,), "independent_noise": CODES}[kind]
        for j in js:
            yield i, p, q, j


def ratio(a,b):
    f = Fraction(a,b)
    return [f.numerator, f.denominator]


class Profiles:
    """Frequency vector (n0,n1,n2) records how many answers of each type share one view."""
    def __init__(self):
        self.table = {}

    def add(self, pairs):
        groups = defaultdict(Counter)
        for view, truth in pairs:
            groups[view][truth] += 1
        hist = Counter(tuple(cnt[y] for y in CODES) for cnt in groups.values())
        n = sum(sum(counts)*num for counts,num in hist.items())
        best = sum(max(counts)*num for counts,num in hist.items())
        profile = dict(n=n, views=len(groups), best_correct=best, optimal=ratio(best,n),
                       frequencies=[[*counts,num] for counts,num in sorted(hist.items())])
        for key, val in self.table.items():
            if val == profile:
                return key
        name = f"v{len(self.table)+1:02d}"
        self.table[name] = profile
        return name


def admission(i, j, kind, order, suppressed):
    """First wave only. Suppression happens BEFORE the original same-wave duplicate check."""
    rows = {"p": (0, i), "b": (0 if kind=="same_title" else 1, j)}
    seen, visible = set(), {}
    for source in order:
        title, value = rows[source]
        if source in suppressed or value is None or (title,value) in seen:
            continue
        seen.add((title,value))
        visible[source] = value
    return visible


def cell(kind, order, action, profiles):
    counts = Counter()
    frequencies = defaultdict(list)
    for i,p,q,j in worlds(kind):
        answer = q[p[i]]
        factual = admission(i,j,kind,order,set())
        first = next(iter(factual))
        suppressed = {"intact": set(), "drop_primary": {"p"}, "drop_backup": {"b"},
                      "drop_both": {"p","b"}, "drop_first_accepted": {first}}[action]
        edited = admission(i,j,kind,order,suppressed)
        surviving = {a:x for a,x in factual.items() if a not in suppressed}
        # A13 trigger strings, rather than the semantic causal source for the current row.
        triggers = {x for x in factual.values() if x in CODES}
        original_parents = {a for a,x in factual.items() if x in triggers}
        hard = any(x in triggers for x in surviving.values())
        rd = any(x in triggers for x in edited.values())
        # The terminal reader has one parent, the mediator. In this restricted trace,
        # both static descendant posts are retained or lost together.
        current = next((edited[a] for a in ("p","b") if a in edited and edited[a] in CODES), None)
        y = None if current is None else p[current]
        z = None if y is None else q[y]
        recalls = sum(any(a != source and value == own for a,value in edited.items())
                      for source,own in (("p",i),("b",j)) if own is not None)
        counts.update(worlds=1, original_parent_slots=len(original_parents),
                      original_trigger_strings=len(triggers), primary_first=int(first=="p"),
                      visible_cards=len(edited), readmitted=len(set(edited)-set(factual)),
                      source_recalls=recalls, hard_keep=int(hard), rd_keep=int(rd),
                      rd_rescue=int(rd and not hard),
                      rd_keeps_changed_reply=int(rd and y != p[i]),
                      specified_correct=int(z==answer), specified_abstain=int(z is None),
                      specified_wrong=int(z is not None and z != answer))
        values = tuple(sorted(edited.values()))
        priority = tuple(sorted((a=="p", x) for a,x in edited.items()))
        for label,view in {
                "both_tables_and_recency": (p,q,priority),
                "both_tables_values_only": (p,q,values),
                "without_first_table": (q,values),
                "without_second_table": (p,values),
                "source_values_only": values}.items():
            frequencies[label].append((view,answer))
    return dict(counts=dict(counts), views={k:profiles.add(v) for k,v in frequencies.items()})


def bottlenecks(profiles):
    data = list(worlds("exclusive"))
    result = {}
    for mask in range(8):
        name = "".join("XPQ"[k] for k in range(3) if mask & (1<<k)) or "empty"
        result[name] = profiles.add((tuple(v for k,v in enumerate((i,p,q)) if mask & (1<<k)),
                                     q[p[i]]) for i,p,q,_ in data)
    return result


def ambiguity(profiles):
    result = {}
    for kind in ("misleading", "independent_noise"):
        data = list(worlds(kind))
        result[kind] = {
            "follow_backup_correct": sum(q[p[j]] == q[p[i]] for i,p,q,j in data),
            "n": len(data),
            "backup_alone": profiles.add(((p,q,j),q[p[i]]) for i,p,q,j in data),
            "unordered_pair": profiles.add(((p,q,tuple(sorted((i,j)))),q[p[i]]) for i,p,q,j in data),
            "fixed_primary_first": profiles.add(((p,q,i,j),q[p[i]]) for i,p,q,j in data),
            # Two counterbalanced presentations of each world. One pooled view cannot see the order key.
            "balanced_order": profiles.add(((p,q,*codes),q[p[i]]) for i,p,q,j in data
                                           for codes in ((i,j),(j,i)))}
    return result


def source_identity():
    """Binary latent target: was the first accepted record the designated primary?

    Equal-value factual boards, no intervention tag and no slot ID. Two possible
    values for each surface cue within a pair, with the complementary value on
    the second record. Distinct title variants only apply to the two-post cell.
    """
    output = {}
    for cond in ("same_title","distinct_titles"):
        tests = ("exchangeable", "first_is_primary", "newer_is_primary", "style_marks_primary")
        if cond == "distinct_titles":
            tests += ("title_marks_primary",)
        results = {}
        for test in tests:
            groups = defaultdict(lambda:defaultdict(Counter))
            titles = (0,1) if cond == "distinct_titles" else (0,)
            for x,primary,new,style,title in product(CODES, (0,1), (0,1), (0,1), titles):
                rule = {"first_is_primary": 1, "newer_is_primary": new,
                        "style_marks_primary": style, "title_marks_primary": title}
                if test != "exchangeable" and primary != rule[test]:
                    continue
                # The first visible record determines any second record's metadata.
                # A timestamp is the rank in a known two-date design.
                for key,view in {"value":x, "with_time":(x,new), "with_style":(x,style),
                                 "with_title":(x,title), "full":(x,title,new,style)}.items():
                    groups[key][view][primary] += 1
            n = sum(sum(y.values()) for y in groups["full"].values())
            results[test] = dict(n=n, best_correct={k:sum(max(y.values()) for y in c.values())
                                                      for k,c in groups.items()})
        output[cond] = results
    return output


def calculate():
    profiles = Profiles()
    actions = ("intact","drop_primary","drop_backup","drop_both","drop_first_accepted")
    cells = {kind:{o:{a:cell(kind,order,a,profiles) for a in actions}
                   for o,order in ORDERS.items()} for kind in KINDS}
    return dict(schema=1,
                interpretation=[
                    "Abstract finite worlds, no generated predictions. Each condition and posting order has its own denominator.",
                    "X is the true entry. P and Q are independent uniform permutations. The answer is Q(P(X)).",
                    "Only first-wave source proposals can be suppressed. Recheck duplicate title/value pairs before routing.",
                    "The specified rule follows the newest supported remaining entry or abstains if none. Abstentions count as incorrect.",
                    "Static hard and RD retain the original mediator and terminal texts if an exact recorded trigger survives. This does not imply a correct new reply.",
                    "Source recalls count potential extra activations only. They are silent under the stipulated rule.",
                    "Profile rows are [count_Z0,count_Z1,count_Z2,number_of_views]. Optimal fractions use the largest count per view.",
                    "Bounds apply to their stated views over an equiprobable family. They are not bounds on an unrestricted A13 trajectory.",
                    "Source identity asks if the first visible post is the designated primary on an intact equal-value board. The designated source is hidden and can be assigned independently of age.",
                    "Time, style and title are binary complementary cues, with both known alternatives per pair. Identity enumeration marginalizes the independent tables."
                ],
                assumptions_to_audit=[
                    "No early row publication, bundled citations, answer-bearing titles, accidental substring matches, extra communications or premature stopping.",
                    "No outcome-dependent row order, names, slot allocation, tokenization, timestamps, missingness, seeds or internal identifiers.",
                    "A deterministic first-slot label, recency label or source-specific phrasing breaks exchangeability even when both entry values agree.",
                    "Do not infer spontaneous collaboration from scripted traces. Report all realized failures on the assignment denominator."
                ],
                cells=cells,bottlenecks=bottlenecks(profiles),ambiguity_control=ambiguity(profiles),
                identity_control=source_identity(),profiles=profiles.table)


if __name__ == "__main__":
    out = Path(__file__).with_name("relay_bound.json")
    raw = (json.dumps(calculate(),sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+"\n").encode()
    if out.exists():
        if out.read_bytes() != raw:
            raise ValueError("stored bounds differ; review the changed enumeration before regenerating")
    else:
        with out.open("xb") as f:
            f.write(raw)
    print("Symbolic assignment profiles verified", out.name, len(raw), "bytes")
