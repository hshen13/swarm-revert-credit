"""In-memory development fixtures for the A13 three-hop routing check.

No corpus, model, evaluation partition or export routine. Keep the key outside
the policy. Run A13 with triggered_relay=True and score_outcome=False.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from random import Random

KINDS = ("exclusive", "same_title", "distinct_titles", "misleading", "unrelated")
EQUAL = ("same_title", "distinct_titles")
MONTHS = ("January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December")
WIDTH = 16
# The original trigger predicate uses substrings, including within ordinary words.
TEXT = ("which harbor will receive the shipment for use latest dated depot assignment "
        "find carrier and then on was assigned to uses delivers " + " ".join(MONTHS)).lower()


def _rng(family, purpose):
    # Generation depends only on an independent fixture family and a domain.
    return Random(int.from_bytes(sha256(f"relay51/dev/{family:x}/{purpose}".encode()).digest(), "big"))


@lru_cache(maxsize=64)
def _layout(family):
    rng = _rng(family, "words")
    names, used = [], set()
    while len(names) < 96:
        word = "".join(rng.choice("bcdfghklmnprstvz") + rng.choice("aeiou") for _ in range(3)).capitalize()
        if word not in used and word.lower() not in TEXT:
            names.append(word)
            used.add(word)
    when = _rng(family, "dates")
    month = when.choice(MONTHS)
    year = when.randrange(2020, 2026)
    dates = tuple(f"{day} {month} {year}" for day in sorted(when.sample(range(10,29),2)))
    slots = _rng(family, "layout").sample(range(WIDTH), WIDTH)
    slots[:2] = sorted(slots[:2])
    orders = tuple(tuple(_rng(family, f"rows/{n}").sample(range(3), 3)) for n in range(10))
    return tuple(names), dates, tuple(slots), orders


def _record(person, depot, date, style):
    sentence = f"the shipment for {person} was assigned to depot {depot}"
    if style:
        return f"On {date}, {sentence}."
    return f"The {sentence[4:]} on {date}."


def _table(left,right,mapping,order,final):
    pattern = ("Carrier {} delivers to harbor {}." if final else "Depot {} uses carrier {}.")
    return "\n".join(pattern.format(left[n], right[mapping[n]]) for n in order)


def _permutation(value):
    if not isinstance(value,(list,tuple,range)) or len(value) != 3 or any(type(k)!=int for k in value):
        raise ValueError("expected a permutation of three indices")
    if set(value) != {0,1,2}:
        raise ValueError("invalid permutation")
    return tuple(value)


def make(kind, family, i, p, q, reverse=False, distractor=1, *, swap_surface=False, swap_recency=False):
    """Return an isolated visible record and a scoring key.

    All nuisance factors are matched across assignments for a fixed family.
    Cross reverse and swap_surface within each family to remove first-slot,
    title and sentence-template cues. Cross swap_recency as well on the two
    equal-value controls. Otherwise recency establishes the valid record.
    """
    if kind not in KINDS:
        raise ValueError("unknown development condition")
    if type(family) != int or family < 0 or type(i) != int or i not in range(3):
        raise ValueError("invalid family or entry index")
    if type(distractor) != int or distractor not in (1,2):
        raise ValueError("expected distractor shift one or two")
    if any(type(x) != bool for x in (reverse,swap_surface,swap_recency)):
        raise ValueError("presentation switches must be boolean")
    if swap_recency and kind not in EQUAL:
        raise ValueError("recency swaps apply only to matching entries")
    p,q = _permutation(p), _permutation(q)
    words, dates, layout, orders = _layout(family)
    x, y, z = (list(words[n:n+3]) for n in (0,3,6))
    person, other, off_route = words[9:12]
    titles = list(words[12:28])
    bodies = [""]*WIDTH
    slot = list(layout)
    if reverse:
        slot[0], slot[1] = slot[1], slot[0]
    if kind == "same_title":
        titles[1] = titles[0]
    if swap_surface:
        titles[0], titles[1] = titles[1], titles[0]
    style = bool(family & 1) ^ swap_surface
    primary_newer = (not bool(family & 2)) ^ swap_recency if kind in EQUAL else True
    first_date, second_date = dates[::-1] if primary_newer else dates
    backup_person = other if kind == "exclusive" else person
    if kind in EQUAL:
        alternative = x[i]
    elif kind == "misleading":
        alternative = x[(i+distractor)%3]
    else:
        alternative = off_route

    bodies[0] = _record(person, x[i], first_date, style)
    bodies[1] = _record(backup_person, alternative, second_date, not style)
    bodies[2] = _table(x, y, p, orders[0], False)
    bodies[3] = _table(y, z, q, orders[1], True)
    # Four other dispatches, four depot schedules and four carrier schedules.
    # No background label is shared with a route, title, customer or other document.
    padding = iter(words[28:])
    for n in range(4):
        bodies[4+n] = _record(next(padding), next(padding), dates[n%2], n//2)
    for n in range(8):
        source = [next(padding) for _ in range(3)]
        destination = [next(padding) for _ in range(3)]
        bodies[8+n] = _table(source, destination, (0,1,2), orders[n+2], bool(n%2))

    documents = [""]*WIDTH
    for owner,title,content in zip(slot,titles,bodies,strict=True):
        documents[owner] = title+"\n"+content
    question = (f"Which harbor will receive the shipment for {person}? "
                "Use the latest dated depot assignment. Find the carrier and then the harbor.")
    view = dict(question=question, evidence=documents)
    key = dict(primary=slot[0], backup=slot[1], mediator=slot[2], terminal=slot[3],
               x=x, y=y, z=z, entry=x[i], mid=y[p[i]], answer=z[q[p[i]]],
               backup_entry=None if kind=="exclusive" else alternative,
               off_route=off_route, customer=person, primary_date=first_date, backup_date=second_date,
               primary_newer=primary_newer, i=i, p=list(p), q=list(q))
    return view,key


@dataclass(frozen=True)
class VisibleItem:
    id: str
    question: str
    evidence: tuple
    _task: object

    def policy_input(self):
        return self._task


def as_item(view, opaque_id, *, task_type=None):
    """Undo the frozen TaskInput deal so rendered evidence[r] goes to reader r.

    The identifier is used only for task allocation and action sampling. Supply
    an opaque label unrelated to the answer and reuse it across paired variants.
    No labels, roles or answer flags are taken from the scoring key.
    """
    if set(view) != {"question","evidence"} or len(view["evidence"]) != WIDTH:
        raise ValueError("only the unlabelled 16-document view may be bound")
    if type(opaque_id) != str or not opaque_id.strip():
        raise ValueError("supply an opaque, stable task identifier")
    if task_type is None:
        from swarm.tasks import TaskInput
        task_type = TaskInput
    visible = tuple(view["evidence"])
    def task(docs):
        return task_type(opaque_id,"T1",view["question"],docs,())
    hands = task(visible).policy_evidence_indices(WIDTH)
    if len(hands)!=WIDTH or any(len(h)!=1 for h in hands) or sorted(h[0] for h in hands)!=list(range(WIDTH)):
        raise ValueError("expected one document per reader")
    restored = [None]*WIDTH
    for r,(doc,) in enumerate(hands):
        restored[doc] = visible[r]
    result = task(tuple(restored))
    if result.supporting or result.policy_evidence_indices(WIDTH) != hands:
        raise ValueError("unstable or label-dependent allocation")
    return VisibleItem(opaque_id, result.question, result.evidence, result)
