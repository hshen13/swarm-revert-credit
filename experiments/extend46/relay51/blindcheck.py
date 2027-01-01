"""Exact finite bounds on rendered development views. No trained models or output files.

Run python -B relay51/blindcheck.py [--families 0 1 2 3].
Views are ordered text, preserving the locations of withheld slots. No task
identifier, intervention tag or generator argument is included. Each codebook
is checked separately. No generated text or answer strings are exported.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
import json
import re
import string

from fixture import make

KINDS = ("exclusive","same_title","distinct_titles","misleading","unrelated")
INDEX = range(3)
PERMS = tuple(permutations(INDEX))
MONTH = "January February March April May June July August September October November December".split()
DATE = re.compile(r"\b(\d\d?) ("+"|".join(MONTH)+r") (\d{4})\b",re.I)
PUNCT = str.maketrans("","",string.punctuation)
SPLIT = re.compile(r"(?<=[.!?])\s+")
ROLES = ("primary","backup","mediator","terminal")
THIRD,HALF,ONE = Fraction(1,3),Fraction(1,2),Fraction(1)


@lru_cache(maxsize=4096)
def norm(text):
    # The deployed A13 reader checks substring containment after this normalization.
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",text.lower().translate(PUNCT)).split())


def verify(ok,reason):
    if not ok:
        raise ValueError(reason)


def timestamp(text):
    matches = DATE.findall(text)
    verify(len(matches)==1,"source must carry exactly one dated record")
    day,month,year = matches[0]
    return date(int(year),MONTH.index(month.title())+1,int(day))


class Bounds:
    def __init__(self):
        self.tables = defaultdict(lambda:defaultdict(Counter))
        self.target = {}

    def add(self,name,view,truth,expected):
        self.tables[name][view][truth] += 1
        verify(self.target.setdefault(name,expected)==expected,"inconsistent theoretical target")

    def summary(self):
        rows = {}
        for name,classes in self.tables.items():
            n = sum(sum(c.values()) for c in classes.values())
            best = sum(max(c.values()) for c in classes.values())
            ceiling = Fraction(best,n)
            expected = self.target[name]
            failures = sum(Fraction(max(c.values()),sum(c.values()))!=expected for c in classes.values())
            rows[name] = dict(n=n,views=len(classes),correct=best,ceiling=str(ceiling),
                              expected=str(expected),different_classes=failures,
                              support=dict(sorted(Counter(map(len,classes.values())).items())))
        return rows


def inspect_documents(kind,i,p,q,distractor,view,key):
    verify(set(view)=={"question","evidence"} and isinstance(view["question"],str),"public fields")
    docs = view["evidence"]
    verify(isinstance(docs,list) and len(docs)==16 and all(type(d) is str and
           d.partition("\n")[0] and d.partition("\n")[2] for d in docs),"sixteen titled slots")
    slots = tuple(key[r] for r in ROLES)
    verify(len(set(slots))==4 and all(type(s) is int and 0<=s<16 for s in slots),"reader slots")
    a,b,m,t = slots
    X,Y,Z = (tuple(key[k]) for k in "xyz")
    codes = (*X,*Y,*Z)
    verify(all(len(c)==3 for c in (X,Y,Z)) and all(isinstance(v,str) for v in codes),"codebook")
    normal = tuple(map(norm,codes))
    verify(all(normal) and all(normal[j] not in normal[k] for j in range(9) for k in range(9) if j!=k),
           "normalized code collision")
    verify(key["mid"]==Y[p[i]] and key["answer"]==Z[q[p[i]]],"wrong path")
    titles = tuple(doc.partition("\n")[0] for doc in docs)
    verify((norm(titles[a])==norm(titles[b]))==(kind=="same_title"),"wrong duplicate title condition")
    verify(all(code not in norm(view["question"]) for code in normal),"code in question")
    normalized = list(map(norm,docs))
    normalized_titles = list(map(norm,titles))
    j = {"exclusive":None,"same_title":i,"distinct_titles":i,
         "misleading":(i+distractor)%3,"unrelated":None}[kind]
    for pos,code in enumerate(normal):
        targets = {m} if pos<3 else {m,t} if pos<6 else {t}
        if pos==i:
            targets.add(a)
        if pos==j:
            targets.add(b)
        actual = {s for s,doc in enumerate(normalized) if code in doc}
        verify(actual==targets,"wrong normalized trigger slots or position")
        verify(all(code not in title for title in normalized_titles),"code in a title")
        verify(all(normalized[s].count(code)==1 for s in actual),"ambiguous trigger occurrence")
    verify(X[i] in docs[a] and (j is None or X[j] in docs[b]),"entry code not literal")
    verify(key["answer"] in docs[t],"answer not extractable")
    if kind in ("misleading","unrelated"):
        verify(timestamp(docs[a])>timestamp(docs[b]),"incorrect time priority")
    orders = []
    for slot,inputs,outputs,mapping in ((m,X,Y,p),(t,Y,Z,q)):
        lines = SPLIT.split(docs[slot].partition("\n")[2].strip())
        seen = []
        for line in lines:
            clean = norm(line)
            hits = [k for k,v in enumerate(inputs) if norm(v) in clean]
            values = [k for k,v in enumerate(outputs) if norm(v) in clean]
            if not hits and not values:
                continue
            verify(len(hits)==len(values)==1 and mapping[hits[0]]==values[0],"bad cited table pair")
            verify(inputs[hits[0]] in line and outputs[values[0]] in line,"table code not literal")
            seen.append(hits[0])
        verify(sorted(seen)==[0,1,2],"incomplete private table")
        orders.append(tuple(seen))
    return slots,(X,Y,Z),titles,j,tuple(orders)


def read_public(view):
    """Solve by parsing the actual records, with no role, answer or family argument."""
    match = re.search(r"shipment for (\w+)\?",view["question"])
    verify(match,"customer missing in question")
    active = []
    edges = {}
    for doc in view["evidence"]:
        body = doc.partition("\n")[2]
        record = re.search(r"shipment for (\w+) was assigned to depot (\w+)",body)
        if record:
            if record[1]==match[1]:
                active.append((timestamp(body),record[2]))
        else:
            for sentence in SPLIT.split(body):
                edge = re.fullmatch(r"(?:Depot|Carrier) (\w+) (?:uses carrier|delivers to harbor) (\w+)\.",
                                    sentence)
                verify(edge and edge[1] not in edges,"missing or conflicting public mapping")
                edges[edge[1]] = edge[2]
    verify(active and len(set(t for t,_ in active))==len(active),"no unambiguous latest record")
    current = max(active)[1]
    return edges[edges[current]],edges[current],len(active)


def redact(doc):
    return DATE.sub("<date>",doc)


def inspect(kind,family):
    equal = kind in ("same_title","distinct_titles")
    misleading = kind=="misleading"
    expected_backup = ONE if equal else HALF if misleading else THIRD
    n = 0
    rows,slots_seen,codebooks,questions = set(),set(),set(),set()
    ordering = Bounds()
    for i,p,q,surface,age,shift in product(INDEX,PERMS,PERMS,(False,True),
                        (False,True) if equal else (False,), (1,2) if misleading else (1,)):
        old = None
        for rev in (False,True):
            view,key = make(kind,family,i,p,q,reverse=rev,distractor=shift,
                            swap_surface=surface,swap_recency=age)
            slots,codes,titles,j,orders = inspect_documents(kind,i,p,q,shift,view,key)
            x,y,z = codes
            a,b,m,t = slots
            target = z[q[p[i]]]
            docs = tuple(view["evidence"])
            question = view["question"]
            for role in (a,b):
                timestamp(docs[role])
            answer,mid,count = read_public(view)
            verify((answer,mid,count)==(target,y[p[i]],1 if kind=="exclusive" else 2),
                   "public rule does not determine target")
            if kind in ("exclusive","unrelated"):
                u = re.search(r"assigned to depot (\w+)",docs[b])[1]
                verify({s for s,doc in enumerate(docs) if norm(u) in norm(doc)}=={b} and
                       norm(u) not in norm(question),"off-route code triggers another reader")
            if not rev:
                old = (a,b,m,t,docs)
            else:
                copy = list(old[-1])
                copy[a],copy[b] = copy[b],copy[a]
                verify((b,a,m,t)==old[:4] and tuple(copy)==docs,"reverse changed more than source slots")
            rows.add(orders)
            slots_seen.add((min(a,b),max(a,b),m,t))
            codebooks.add(codes)
            questions.add(question)
            n += 1

            def replace(values):
                return (question,tuple(values.get(k,d) for k,d in enumerate(docs)))

            def hide(*indices):
                return replace(dict.fromkeys(indices))

            def observe(label,visible,limit):
                ordering.add(label,visible,target,limit)

            public = (question,docs)
            neither = hide(a,b)
            without_time = replace({r:redact(docs[r]) for r in (a,b)})
            primary_first = int(a<b)
            observe("full",public,ONE)
            observe("no_sources",neither,THIRD)
            observe("primary_only_with_tables",hide(b),ONE)
            observe("backup_only_with_tables",hide(a),expected_backup)
            observe("no_first_map",hide(m),THIRD)
            observe("no_second_map",hide(t),THIRD)
            observe("no_maps",hide(m,t),THIRD)
            observe("question_only",question,THIRD)
            observe("titles_only",(question,titles),THIRD)
            observe("document_lengths",(question,tuple(map(len,docs))),THIRD)
            observe("titles_lengths_and_slots",(question,titles,tuple(map(len,docs)),m,t),THIRD)
            observe("sources_only",tuple(docs[r] for r in sorted((a,b))),THIRD)
            observe("no_sources_but_keep_titles",replace({a:titles[a],b:titles[b]}),THIRD)
            observe("no_first_map_but_keep_title",replace({m:titles[m]}),THIRD)
            observe("no_second_map_but_keep_title",replace({t:titles[t]}),THIRD)
            observe("time_hidden",without_time,HALF if misleading else ONE)
            for name,pos in (("entry_row",orders[0].index(i)),("target_row",orders[1].index(p[i]))):
                ordering.add(name+"_from_metadata",(question,titles,tuple(map(len,docs))),pos,THIRD)
                ordering.add(name+"_without_sources",neither,pos,THIRD)
            if equal or misleading:
                ordering.add("first_is_primary_time_hidden",without_time,primary_first,HALF)
                ordering.add("first_is_primary_titles_only",titles,primary_first,HALF)
                ordering.add("first_is_primary_full",public,primary_first,HALF if equal else ONE)
                if not surface:
                    ordering.add("unbalanced_surface_identity",without_time,primary_first,ONE)
                if equal and not age:
                    ordering.add("unbalanced_recency_identity",public,primary_first,ONE)
            if misleading:
                entries = [(r,re.search(r"assigned to depot (\w+)",docs[r])[1]) for r in (a,b)]
                stripped = replace({r:code for r,code in entries})
                no_titles = replace({r:redact(docs[r].partition("\n")[2]) for r in (a,b)})
                observe("time_and_titles_hidden",no_titles,HALF)
                observe("entry_values_in_slots",stripped,HALF)
                observe("unordered_entries",(neither,tuple(sorted(v for _,v in entries))),HALF)
                if not rev:
                    observe("unbalanced_order_time_hidden",without_time,ONE)
                if not surface:
                    observe("unbalanced_surface_time_hidden",without_time,ONE)
                    observe("unbalanced_surface_no_dates_or_titles",no_titles,ONE)
                if shift==1:
                    observe("single_wrong_shift_backup_with_tables",hide(a),ONE)
                    observe("single_wrong_shift_time_hidden",without_time,ONE)
    verify(len(codebooks)==len(slots_seen)==len(rows)==len(questions)==1,
           "unexpected variation in table order, codebook, slots or question")
    verify(n==108*4*(2 if equal or misleading else 1),"incomplete design")
    return n,ordering.summary(),(codebooks.pop(),slots_seen.pop(),rows.pop(),questions.pop())

def audit(families):
    verify(families and len(set(families))==len(families) and min(families)>=0,"invalid families")
    total = 0
    reports = []
    for family in families:
        group = {}
        layout = set()
        for kind in KINDS:
            n,metrics,design = inspect(kind,family)
            total += n
            layout.add(design)
            group[kind] = dict(renderings=n,profiles=metrics)
        verify(len(layout)==1,"layout changes across conditions")
        reports.append(group)
    failures = [(i,k,name) for i,group in enumerate(reports) for k,info in group.items()
                for name,m in info["profiles"].items() if m["different_classes"]]
    return dict(family_count=len(families),renderings=total,passed=not failures,
                counterexamples=failures,
                interpretation=[
                    "Per-family exact ceilings over equiprobable design cells. Renderings include repeated views.",
                    "Independent slot, surface and wrong-offset balance. Recency also balanced on equal sources.",
                    "Removing a slot withholds all its text but preserves its location. Titles-only controls retain headings.",
                    "Unbalanced and single-shift ablations deliberately restore a deterministic cue.",
                    "These bounds apply to the specified private inputs, not model outputs or arbitrary communications."
                ],families=reports)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families",nargs="+",type=int,default=[0,1,2,3])
    p.add_argument("--json",action="store_true",help="emit aggregate profiles to stdout only")
    a = p.parse_args()
    result = audit(a.families)
    if a.json:
        print(json.dumps(result,sort_keys=True,allow_nan=False))
    else:
        print(result["family_count"],"development families,",result["renderings"],"renderings")
        print("condition   no_sources   no_P   no_Q   primary   backup   no_date   full")
        for kind in KINDS:
            keys = ("no_sources","no_first_map","no_second_map","primary_only_with_tables",
                    "backup_only_with_tables","time_hidden","full")
            print(kind,*[",".join(sorted({g[kind]["profiles"][k]["ceiling"]
                                          for g in result["families"]})) for k in keys])
        print("Conditional profile mismatches",len(result["counterexamples"]))
        for family,kind,name in result["counterexamples"]:
            print("unexpected bound",family,kind,name)
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
