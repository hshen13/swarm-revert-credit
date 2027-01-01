"""CPU checks for split integrity, visibility, message masking and solvability."""

from collections import Counter, defaultdict
from itertools import combinations
import json
import re
import unittest

if __package__:
    from . import task
else:
    import task


SIZES = {"train": 64, "test": 64, "check": 4}
LETTERS = "ABCD"
CARDS = ("L0", "L1", "R0", "R1")


def ticket_item(text):
    ticket, = re.findall(r"^Requested ticket = (\w+)$", text, re.M)
    ledger = dict(re.findall(r"^(\w+) -> ([ABCD])$", text, re.M))
    assert len(ledger) == 4
    return ledger[ticket]


def printed_facts(text, item):
    rows = re.findall(r"^Item " + item + r"  ([LR01 ]+)$", text, re.M)
    assert rows
    return {card for line in rows for card in line.split()}


def dock(text, cards):
    guide = dict(re.findall(r"^(L[01] R[01]) -> ([ABCD])$", text, re.M))
    assert len(guide) == 4
    return LETTERS.index(guide[" ".join(sorted(cards))])


class DispatchTest(unittest.TestCase):
    def test_generation(self):
        seen_rows = set()
        seen_maps = set()
        for split, n in SIZES.items():
            data = task.generate(split)
            self.assertEqual(len(data), 4 * n)
            self.assertEqual(json.loads(json.dumps(data)), task.generate(split))
            self.assertEqual(Counter(r["priority"] for r in data), {0: 2*n, 1: 2*n})
            self.assertEqual(Counter((len(r["fields_B"]), len(r["fields_C"])) for r in data),
                             {(2, 2): 2*n, (1, 2): n, (2, 1): n})
            for role in "BC":
                fields = [r["fields_" + role] for r in data]
                self.assertTrue(all(sorted(x) in [[0], [1], [0, 1]] for x in fields))
                if n == 64:
                    self.assertEqual(fields.count([0]), n // 2)
                    self.assertEqual(fields.count([1]), n // 2)
            for block in range(n):
                group = data[4*block:4*block+4]
                row = group[0]
                core = tuple(tuple(row[key]) for key in ("dispatch", "records", "docks"))
                self.assertNotIn(core, seen_maps)
                seen_maps.add(core)
                for perm in (*core, *(row["order_" + role] for role in "ABCD")):
                    self.assertEqual(sorted(perm), list(range(4)))
                self.assertEqual(row["block"], block)
                for i, other in enumerate(group):
                    self.assertEqual(other, dict(row, request=i))
                    self.assertTrue({"target", "answer", "label", "split"}.isdisjoint(other))
                    # A complete instance is distinct even without bookkeeping fields.
                    key = task.prompt(other, "solo")
                    self.assertNotIn(key, seen_rows)
                    seen_rows.add(key)
                self.assertEqual(sorted(task.route(r) for r in group), list(range(4)))
                self.assertEqual(sorted(task.target(r) for r in group), list(range(4)))
            data[0]["dispatch"][0] = -1
            self.assertNotIn(-1, data[1]["dispatch"])
            self.assertNotIn(-1, task.generate(split)[0]["dispatch"])
        self.assertEqual(len(seen_maps), sum(SIZES.values()))

    def test_only_local_inputs_and_observable_actions(self):
        for split in SIZES:
            for row in task.generate(split)[::4]:
                for role in ("A", "B", "C", "D", "solo", "long"):
                    keys = {
                        "A": ("request", "dispatch", "order_A"),
                        "B": ("order_B", "fields_B", "records"),
                        "C": ("order_C", "fields_C", "records"),
                        "D": ("order_D", "docks"),
                    }.get(role, tuple(set(row) - {"priority", "block"}))
                    # No lookup of any nonlocal keys is possible here.
                    local = {key: row[key] for key in keys}
                    ctx = 0 if role in "BC" else (3, 1) if role == "D" else None
                    self.assertEqual(task.prompt(local, role, ctx), task.prompt(row, role, ctx))
                    self.assertEqual(task.allowed(local, role), task.allowed(row, role))
                    if role not in "BC":
                        self.assertEqual(task.allowed(local, role), tuple(range(4)))
                        continue
                    fields = row["fields_" + role]
                    allowed = tuple(v for v in range(4) if v // 2 in fields)
                    self.assertEqual(task.allowed({"fields_" + role: fields}, role), allowed)
                    p = task.prompt(local, role, 0)
                    self.assertEqual(re.findall(r"([A-D])=([LR][01])", p),
                                     [(LETTERS[i], CARDS[i]) for i in allowed])
                    if len(fields) == 1:
                        # Toggle only the hidden field for every item.
                        mask = 1 if fields[0] == 0 else 2
                        swapped = dict(local, records=[x ^ mask for x in row["records"]])
                        for ctx in (None, *range(4)):
                            self.assertEqual(task.prompt(swapped, role, ctx), task.prompt(local, role, ctx))

    def test_breaking_the_chain(self):
        for split in SIZES:
            data = task.generate(split)
            for offset in range(0, len(data), 4):
                group = data[offset:offset+4]
                for role in "BCD":
                    self.assertEqual(len({task.prompt(r, role, None) for r in group}), 1)
                # For a fixed reported field either value is consistent with
                # two destinations. This bound need not hold under field choice.
                for field in (0, 1):
                    answers = defaultdict(set)
                    for row in group:
                        card = task.facts(row, task.route(row))[field]
                        answers[task.prompt(row, "D", (card,))].add(task.target(row))
                    self.assertEqual(sorted(map(len, answers.values())), [2, 2])
                for i, j in combinations(range(4), 2):
                    self.assertEqual(task.prompt(group[0], "D", (i, j)),
                                     task.prompt(group[0], "D", (j, i)))
                for i in range(4):
                    self.assertEqual(task.prompt(group[0], "D", (i, i)),
                                     task.prompt(group[0], "D", (i,)))

    def test_one_fixed_clerk_capacity(self):
        # In each block D has a fixed guide and four different targets. With
        # exactly one report from the same clerk, at most as many targets are
        # distinguishable as there are available actions. In a full view, a
        # truthful but adaptive one-card code can distinguish all four pairs.
        # For instance 00 -> L0, 01 -> R1, 10 -> R0 and 11 -> L1.
        code = (0, 3, 2, 1)
        self.assertEqual(len(set(code)), 4)
        for split in SIZES:
            rows = task.generate(split)
            for role in "BC":
                capacity = 0
                for row in rows[::4]:
                    actions = task.allowed(row, role)
                    capacity += len({task.prompt(row, "D", (x,)) for x in actions})
                    if len(actions) == 4:
                        for item, pair in enumerate(row["records"]):
                            self.assertIn(code[pair], task.facts(row, item))
                self.assertEqual(capacity * 8, len(rows) * 7)

    def test_public_tables_against_oracle(self):
        for split in SIZES:
            for row in task.generate(split):
                direct = task.prompt(row, "solo")
                long = task.prompt(row, "long")
                self.assertEqual(direct.rsplit("\n", 1)[0], long.rsplit("\n", 1)[0])
                self.assertIn("FINAL: X", long.splitlines()[-1])
                dispatch = task.prompt(row, "A")
                item = ticket_item(dispatch)
                self.assertEqual(item, ticket_item(direct))
                self.assertEqual(LETTERS.index(item), task.route(row))
                true_cards = printed_facts(direct, item)
                self.assertEqual(tuple(CARDS.index(c) for c in sorted(true_cards)),
                                 task.facts(row, LETTERS.index(item)))
                self.assertEqual(dock(direct, true_cards), task.target(row))
                choices = []
                for role in "BC":
                    p = task.prompt(row, role, LETTERS.index(item))
                    self.assertIn("Requested item = " + item, p)
                    choices.append(printed_facts(p, item))
                    self.assertEqual(choices[-1], {CARDS[c] for c in task.allowed(row, role)} & true_cards)
                # At least one complementary pair can be sent in every state.
                self.assertTrue(any({b, c} == true_cards for b in choices[0] for c in choices[1]))
                receiver = task.prompt(row, "D", tuple(CARDS.index(c) for c in true_cards))
                received, = re.findall(r"^Reported cards = ([LR01 ]+)$", receiver, re.M)
                self.assertEqual(dock(receiver, received.split()), task.target(row))

    def test_input_guards(self):
        row = task.generate("check")[0]
        with self.assertRaises(ValueError):
            task.generate("other")
        for value in (-1, 4, False, "2", 2.5):
            with self.assertRaises(ValueError):
                task.prompt(row, "B", value)
            with self.assertRaises(ValueError):
                task.prompt(row, "D", (value,))
        for role in ("solo", "long", "A"):
            with self.assertRaises(ValueError):
                task.prompt(row, role, (1, 2))
        with self.assertRaises(ValueError):
            task.prompt(row, "unknown")
        with self.assertRaises(ValueError):
            task.allowed(row, "unknown")


if __name__ == "__main__":
    unittest.main()
