"""Pre-generation, all-or-none split audit. Pure CPU, no dataset or label loader.

A custodian freezes complete train/dev/original histories, a proposed new panel
and any non-selected bridge rows from the screening universe BEFORE any run.
No outcomes, aliases, answers, decompositions or answerability flags accepted.
views[part] = [{id, question, evidence: ["title\\nbody", ...]}, ...].
private[part] = [{id, slots: [zero-based support indices], components: [hop IDs]}].
IDs and hop IDs need consistent namespaces across partitions. Include historical
development and evaluation exposures in dev and original. Only bridge can be [].

The custodian calls review and, after independent approval, release. Only the
returned sanitized list and an independently approved visible digest may cross
to generation. Never send the report, source IDs, support table or partition pins.
Use bind on that list before answer57.design. No row filtering, retries or I/O.
Coverage and the provenance of metadata and text require separate verification.
"""
from collections import Counter
from hashlib import sha256
from html import unescape
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
from pathlib import Path
import json
import unicodedata as ud

HERE = Path(__file__).resolve()
BASE = HERE.parents[3]/"compact31/checks/src/followup/split"
FROZEN = {"build": "576ca5d89cec7dab61ad883253ab4fc2a139592554e205e6fbac7df03a79a658",
          "clusters": "5a335f15fd3e062dafe814945c85f0e6a1dde9fe0d9a641370457806e7e9a2f0"}
PARTS = ("train","dev","original","new","bridge")


def need(value, reason):
    if not value:
        raise ValueError(reason)


def _load(name):
    path = BASE/(name+".py")
    need(sha256(path.read_bytes()).hexdigest() == FROZEN[name], "unexpected split code")
    spec = spec_from_file_location("_blind74_"+name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


legacy, clusters = _load("build"), _load("clusters")


def _wire(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(obj):
    return sha256(_wire(obj)).hexdigest()


def source():
    return digest(dict(code=sha256(HERE.read_bytes()).hexdigest(), dependencies=FROZEN,
                       unicode=ud.unidata_version))


def _freeze(obj, pin):
    raw = _wire(obj)
    need(sha256(raw).hexdigest() == pin, "unapproved or incomplete input")
    return json.loads(raw)


def _text(x):
    return type(x) is str and bool(x.strip())


def _forms(text):
    """Legacy exact + Unicode word and compact keys, with and without articles."""
    need(_text(text), "empty field")
    raw = ud.normalize("NFKD", unescape(ud.normalize("NFKC", text)).casefold())
    chars = (c for c in raw if ud.category(c) != "Cf" and not ud.combining(c))
    words = "".join(c if c.isalnum() else " " for c in chars).split()
    need(words, "field has no lexical content")
    clean = [w for w in words if w not in ("a","an","the")]
    tokens = {clusters.normalize(text), " ".join(clean or words)} - {""}
    return tokens | ({"".join(words), "".join(clean)} - {""}), tokens


def _row(v, meta):
    need(type(v) is dict and set(v) == {"id","question","evidence"} and _text(v["id"])
         and type(v["evidence"]) is list and v["evidence"], "invalid view")
    need(type(meta) is dict and set(meta) == {"id","slots","components"}
         and meta["id"] == v["id"], "wrong private projection")
    slots, hops = meta["slots"], meta["components"]
    need(type(slots) is list and slots and all(type(i) is int and 0 <= i < len(v["evidence"]) for i in slots)
         and len(set(slots)) == len(slots) and type(hops) is list and hops
         and all(_text(x) or type(x) is int and x >= 0 for x in hops), "invalid private indices")
    q, qw = _forms(v["question"])
    row = dict(ids={v["id"]}, question=q, question_words=qw, hops={str(x) for x in hops},
               title=set(), evidence=set(), evidence_words=set(), support=set(), documents=set())
    for i,doc in enumerate(v["evidence"]):
        need(_text(doc), "invalid passage")
        title, sep, body = doc.partition("\n")
        need(sep, "require title and body")
        titles, _ = _forms(title)
        bodies, words = _forms(body)
        row["title"].update(titles)
        row["evidence"].update(bodies)
        row["evidence_words"].update(words)
        keys = {"t:"+t for t in titles} | {"b:"+b for b in bodies}
        row["documents"].update(keys)
        if i in slots:
            row["support"].update(keys)
    return row


def _pair(left, right):
    # Reuse the frozen exact set-Jaccard prefix algorithm, including threshold ties.
    fields = ("ids","question","title","evidence","hops","support","support_cluster","document_cluster")
    indexed = {k:set().union(*(r[k] for r in left)) for k in fields}
    near = {k:legacy.Near((t for r in left for t in r[k+"_words"]), cut)
            for k,cut in (("question",17),("evidence",18))}
    totals = Counter()
    for r in right:
        hits = {k:bool(r[k] & indexed[k]) for k in fields}
        for k, index in near.items():
            hits[k+"_near"] = any(index.matches(t) for t in r[k+"_words"])
        hits["support_indirect"] = hits["support_cluster"] and not hits["support"]
        hits["document_indirect"] = hits["document_cluster"] and not (hits["title"] or hits["evidence"])
        hits["any"] = any(hits.values())
        totals.update({k:int(value) for k,value in hits.items()})
    return dict(total=len(right), **totals)


def _visible(new):
    return [dict(id=f"blind74_{i:010d}", question=v["question"], evidence=v["evidence"])
            for i,v in enumerate(new)]


def _audit(views, private, *, views_pin, private_pin, source_pin):
    need(source() == source_pin, "unapproved split logic")
    views, private = _freeze(views, views_pin), _freeze(private, private_pin)
    need(type(views) is type(private) is dict and set(views) == set(private) == set(PARTS),
         "incomplete partition roster")
    rows, all_rows = {}, []
    for part in PARTS:
        a,b = views[part],private[part]
        need(type(a) is type(b) is list and len(a) == len(b) and (a or part == "bridge"),
             "missing rows or annotations")
        rows[part] = [_row(v, m) for v,m in zip(a,b,strict=True)]
        need(len(set().union(*(r["ids"] for r in rows[part]))) == len(a), "duplicate source ID")
        all_rows.extend(rows[part])
    # Compute closure ONCE over the entire universe. Even an unselected row can
    # join two partitions. Keep support and all-evidence closures distinct.
    for key, field in (("support","support_cluster"),("documents","document_cluster")):
        labels = clusters.groups([r[key] for r in all_rows])
        for r, label in zip(all_rows, labels, strict=True):
            r[field] = {label}
    pairs = {a+"_to_"+b:_pair(rows[a],rows[b]) for a,b in combinations(PARTS[:4],2)}
    # Preserve the earlier split builder's within-panel question novelty rule.
    seen, near, repeats = set(), legacy.Near([],17), 0
    for row in rows["new"]:
        repeats += int(bool(seen & row["question"]) or
                       any(near.matches(t) for t in row["question_words"]))
        seen.update(row["question"])
        for t in row["question_words"]:
            near.add(t)
    passed = repeats == 0 and not any(pairs[p+"_to_new"]["any"] for p in PARTS[:3])
    report = dict(schema=74, source=source_pin, views=views_pin, private=private_pin,
                  counts={p:len(rows[p]) for p in PARTS}, pairs=pairs, repeated_new=repeats, passed=passed,
                  visible=digest(_visible(views["new"])) if passed else None)
    return report, views["new"]


def review(views, private, *, views_pin, private_pin, source_pin):
    """Private aggregate only. Each pair counts affected RHS rows, with overlaps.
    Historical contacts are reported. Any new-to-history hit blocks the panel.
    """
    return _audit(views, private, views_pin=views_pin, private_pin=private_pin, source_pin=source_pin)[0]


def release(views, private, *, views_pin, private_pin, source_pin, review_pin):
    """Custodian only. No subset selection and no transfer of source identifiers."""
    report, new = _audit(views, private, views_pin=views_pin, private_pin=private_pin, source_pin=source_pin)
    need(digest(report) == review_pin and report["passed"], "unapproved or overlapping panel")
    visible = _visible(new)
    bind(visible, visible_pin=report["visible"])
    return visible


def bind(visible, *, visible_pin):
    """Generation receives a visible-only list and its external approval pin."""
    visible = _freeze(visible, visible_pin)
    need(type(visible) is list and visible, "empty panel")
    for i,v in enumerate(visible):
        need(type(v) is dict and set(v) == {"id","question","evidence"} and v["id"] == f"blind74_{i:010d}"
             and type(v["evidence"]) is list and v["evidence"] and
             all(_text(s) and v["id"] not in s for s in [v["question"],*v["evidence"]]), "invalid blind view")
    return dict(enumerate(visible)), [dict(question=i,cluster=i) for i in range(len(visible))]
