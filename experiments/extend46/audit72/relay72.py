"""In-memory receiver controls for all audit71 lookup examples, no model or data I/O.

The upstream trace is always the unedited scripted lookup. At each preassigned
receiver we vary two slots of the existing A13 *request*, without rerouting,
resampling earlier actions or feeding a response back to the next receiver.
Only the current arrow value and the instruction pointer may differ between
the four controlled prompts. The untouched prompt is a separate reference.
"""
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
import json
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit71"))
import relaycheck71 as rc
from relaycheck71 import api, check
from test_fixture import CODE, routes

MASK = "[MASK]"
BOARD = "\n\nBoard:"
LOCAL = "\n\nYour evidence:\n"
START, END = ("\n\n" + api.TRIGGER_INSTRUCTION).split("{values}")
ARROW = " \u2192 "
CELLS = {"neither": (False, False), "board": (True, False),
         "instruction": (False, True), "both": (True, True)}
ROLES = {"mediator": (2, "mid"), "terminal": (3, "answer")}
READERS = ("board_lookup", "instruction_lookup", "either_lookup", "first_row", "citation_lookup")


class Trace(rc.Scripted):
    def __init__(self):
        super().__init__()
        self.calls = {}

    def generate(self, requests):
        for q in requests:
            check(q.action not in self.calls, "repeated action")
            self.calls[q.action] = q
        return super().generate(requests)


def capture(view, protocol):
    """Record unlabelled factual requests only. No role or scoring key argument."""
    check(protocol in rc.PROTOCOLS, "unknown schedule")
    engine = Trace()
    item = rc.as_item(view, "opaque", task_type=api.TaskInput)
    work = [(item, 0, dict(triggered_relay=True, score_outcome=False, train_answerer=False))]
    if protocol == "natural":
        row, = api.run_batch(engine, work, 16)
    else:
        row, = rc.fixed._batch(api, engine, work, 16)
    check(row["em"] is row["f1"] is None, "premature scoring")
    return engine.calls


def split(text):
    """Split the actual native admission, table and trigger template without a key."""
    check(text.count(BOARD) == text.count(LOCAL) == text.count(START) == 1 and text.endswith(END),
          "unexpected receiver template")
    lead, rest = text.split(BOARD)
    board, rest = rest.split(LOCAL)
    doc, cue = rest[:-len(END)].split(START)
    check(board.count(ARROW) in (1, 2), "unexpected source history")
    prefix, tail = board.rsplit(ARROW, 1)
    current, separator, citation = tail.partition(': "')
    check(separator and citation.endswith('"'), "missing citation")
    left, right = routes(doc)
    table = left or right
    check(bool(left) != bool(right) and len(table) == len(set(table.values())) == 3,
          "not a three-row receiver")
    check(current in (*table, MASK) and cue in (*table, MASK) and
          (MASK in (current, cue) or current == cue), "invalid or conflicting pointers")
    return lead, board, doc, cue, current, table


def controls(q):
    """No gold, role index, hidden table or generated answer is needed."""
    lead, board, doc, cue, current, table = split(q.text)
    check(q.input_ids is None and MASK not in q.text and current == cue and cue in table,
          "require the untouched, single-trigger request")
    # A terminal sees both the first receipt and the mediator's citation of it.
    # Remove every upstream code, including occurrences outside the arrow field.
    values = [line.split(': "', 1)[0] for line in board.split(ARROW)[1:]]
    check(len(values) == len(set(values)) and all(re.fullmatch(CODE, k) for k in values)
          and [board.count(k) for k in values] == ([2] if len(values) == 1 else [3, 2]),
          "unexpected value copies")
    hidden = board
    for k in values:
        hidden = hidden.replace(k, MASK)
    prefix, tail = hidden.rsplit(ARROW, 1)
    check(tail.startswith(MASK), "missing pointer slot")
    def variant(on_board, in_cue):
        value = current if on_board else MASK
        pointer = cue if in_cue else MASK
        text = (lead + BOARD + prefix + ARROW + value + tail[len(MASK):] +
                LOCAL + doc + START + pointer + END)
        return replace(q, text=text)
    return {name: variant(*flags) for name, flags in CELLS.items()}


def respond(q, reader):
    """Parse only the chosen pointer(s). No scoring key or donor request."""
    if reader == "first_row":
        return rc.FirstRow().predict(q)
    if reader == "citation_lookup":
        return rc.Scripted().predict(q)
    check(reader in READERS, "unknown reader")
    prior, _, rest = q.text.partition(LOCAL)
    doc, _, instruction = rest.partition(START)
    values = []
    if reader != "instruction_lookup":
        values.append(prior.rsplit(ARROW, 1)[1].split(': "', 1)[0])
    if reader != "board_lookup":
        values.append(instruction.removesuffix(END))
    selector = next((x for x in values if x != MASK), None)
    a, z = routes(doc)
    return "VALUE: " + (a or z)[selector] if selector else "NONE"


def validate(triplet):
    """Check all visible request bytes and metadata, conditional on the table."""
    check(len(triplet) == 3, "missing rotation")
    common = triplet[0]["neither"]
    lead, _, doc, _, _, table = split(common.text)
    seen = set()
    for panel in triplet:
        check(set(panel) == set(CELLS) | {"native"} and panel["neither"] == common, "nonconstant blind input")
        original = panel["native"]
        _, _, _, cue, field, _ = split(original.text)
        check(cue == field and cue in table and MASK not in original.text, "bad native pointer")
        check({name: panel[name] for name in CELLS} == controls(original), "altered controlled request")
        seen.add(field)
        for name, req in panel.items():
            check(replace(req, text=common.text) == common and len(req.text) == len(common.text)
                  and len(req.text.encode()) == len(common.text.encode()), "changed action, seed or length")
            a, visible, local, pointer, code, _ = split(req.text)
            check((a, local) == (lead, doc), "common question or evidence drift")
            if name == "native":
                continue
            on_board, in_cue = CELLS[name]
            check(code == (field if on_board else MASK) and pointer == (cue if in_cue else MASK),
                  "wrong intervention")
            check(visible == split(panel["board" if on_board else "neither"].text)[1],
                  "instruction changed board")
            check(visible.count(field) == int(on_board) and
                  all(v not in visible for v in set(table) - {field}), "unmasked citation")
            # Replacing just the two predefined slots must restore the SAME
            # complete blind request. Catch differences in punctuation or layout.
            before, tail = visible.rsplit(ARROW, 1)
            restored = a+BOARD+before+ARROW+MASK+tail[len(code):]+LOCAL+local+START+MASK+END
            check(restored == common.text, "off-slot content changed")
    check(seen == set(table), "incomplete selector rotation")


def panels(kind, first, second, reverse, protocol):
    """Synchronized rotations. Only the evaluator receives the target strings."""
    samples = {role: [] for role in ROLES}
    targets = {role: [] for role in ROLES}
    for i in range(3):
        view, key = rc.fixture(kind, first, second, reverse, i)
        calls = capture(view, protocol)
        for role, (wave, target) in ROLES.items():
            action = f"wave:{wave}:reader:{key[role]}"
            check(action in calls, "preassigned receiver absent")
            q = calls[action]
            samples[role].append(dict(native=q, **controls(q)))
            targets[role].append(key[target])
    for role in ROLES:
        validate(samples[role])
        check(len(set(targets[role])) == 3, "targets must rotate")
    return samples, targets


def measure(triplet, targets):
    validate(triplet)
    check(len(targets) == len(set(targets)) == 3, "missing or repeated targets")
    out = {}
    for name in ("native", *CELLS):
        queries = [row[name] for row in triplet]
        # Equality classes of complete requests give the exact best deterministic
        # lookup count on these three equally weighted, distinct targets.
        size = len({rc.pe.digest(asdict(q)) for q in queries})
        check(size == (1 if name == "neither" else 3), "unexpected visible class count")
        stats = Counter(assigned=3, triplets=1, distinct_requests=size,
                        best_deterministic_count=size)
        for rule in READERS:
            outputs = [respond(q, rule) for q in queries]
            correct = sum(x == "VALUE: "+y for x, y in zip(outputs, targets, strict=True))
            check(correct <= size, "deterministic control exceeds visible bound")
            stats[rule+"_correct"] = correct
            stats[rule+"_all_correct"] = int(correct == 3)
            stats[rule+"_constant"] = int(len(set(outputs)) == 1)
            stats[rule+"_abstentions"] = outputs.count("NONE")
        out[name] = stats
    return out


def exercise():
    results = {}
    for protocol, kind in product(rc.PROTOCOLS, rc.KINDS):
        cells = {role: {name: Counter() for name in ("native", *CELLS)} for role in ROLES}
        lengths = {role: set() for role in ROLES}
        for first, second, reverse in product(range(3), range(3), (False, True)):
            inputs, targets = panels(kind, first, second, reverse, protocol)
            for role in ROLES:
                for name, scores in measure(inputs[role], targets[role]).items():
                    cells[role][name].update(scores)
                lengths[role].add(len(inputs[role][0]["native"].text))
        for role in ROLES:
            check(all(x["assigned"] == 54 and x["triplets"] == 18 for x in cells[role].values()),
                  "incomplete preassigned inventory")
        results.setdefault(protocol, {})[kind] = dict(
            cells=cells, user_text_characters={k: sorted(v) for k,v in lengths.items()})
    return dict(scope="Scripted, conditional receiver checks. Each of 216 audit71 lookup cases contributes two receivers.",
                controls="Two independently masked slots. The native reference retains redundant copies and citations.",
                budget="Equal action seeds, output caps, user characters and UTF-8 bytes within each triplet. Token counts unknown.",
                limits="Masking a citation or trigger is artificial. The instruction may refer to a hidden value. Schedules reuse tables.",
                protocols=results)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use normal Python")
    print(json.dumps(exercise(), sort_keys=True, indent=2))
