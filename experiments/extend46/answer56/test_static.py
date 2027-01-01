"""Synthetic-only differential tests. Run python -B answer56/test_static.py."""
import ast
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "relay51"), str(HERE.parent / "answer55"),
                str(HERE.parent / "relay53")]
import static
import errors
import fixed
from test_fixture import ROOT, Scripted, frozen, as_item, make, run


def extract(path, pin, names, **ns):
    """Load only reference edit functions. No trainer, model or corpus imports."""
    src = path.read_bytes()
    if sha256(src).hexdigest() != pin:
        raise ValueError("unexpected reference script " + str(path))
    selected = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(v, ast.Name) and v.id == "DUPLICATE" for v in node.targets):
            selected.append(node)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), ns)
    return ns


api = frozen(ROOT)
cone = extract(ROOT / "ours_a21.py",
               "d37712aa17c6053accb1dd264ed5bfb450d5f3e326829da3aec11c3ca3dab448",
               {"trigger_parents", "cone"}, defaultdict=defaultdict)["cone"]
repair = extract(HERE.parent / "historical_repair.py",
                 "a962aa57125e89565fbac6424d6a68fbd6f59ae1423353cf3f196efa3434d22d",
                 {"key", "digest", "substitute"}, check_card=api.check_card,
                 cone=cone, json=json, sha256=sha256)["substitute"]
reconstruct = extract(HERE.parent / "learning/learning46.py",
                      "a857c5075113335068bc90f6dfc4aa25c74417cd1accd6b5baa58c55391549db",
                      {"key", "digest", "reconstruct", "require"}, check_card=api.check_card,
                      json=json, sha256=sha256)["reconstruct"]


def generated(docs, calls, same_title=()):
    """Produce native triggered A13 rows from invented tokens only."""
    class Proposals(Scripted):
        def predict(self, req):
            _, w, role, *reader = req.action.split(":")
            if role == "answerer":
                return "MORE" if int(w) <= 3 else "ANSWER: unknown"
            value = calls.get((int(w), int(reader[0])))
            return "VALUE: " + value if value else "NONE"

    evidence = [f"Ledger {0 if r in same_title else r}\n{doc}." for r, doc in enumerate(docs)]
    evidence.extend(f"Archive {r}\nEmpty." for r in range(len(evidence), 16))
    visible = dict(question="Which record closes the route?", evidence=evidence)
    item = as_item(visible, "opaque", task_type=api.TaskInput)
    row, = api.run_batch(Proposals(), [(item, 0, dict(triggered_relay=True, score_outcome=False))], 16)
    return item, row


def timely():
    return generated(["Alpha", "Alpha", "Alpha Bravo", "Bravo Charlie"],
                     {(1,0): "Alpha", (1,1): "Alpha", (2,2): "Bravo", (3,3): "Charlie"}, (0,1))


def values(board):
    return [(x["wave"], x["reader"], x["value"]) for x in board]


class Tests(unittest.TestCase):
    def compare(self, item, row):
        before = deepcopy(row)
        task = item.policy_input()
        numbered = [api.sentences(task, hand) for hand in task.policy_evidence_indices(row["share_count"])]
        waves = row["waves"]
        board = waves[-1]["board"]
        writes = {(w["wave"], s["reader"]): s for w in waves for s in w["readers"]}
        result = {}
        for i, card in enumerate(board):
            source = card["wave"], card["reader"]
            gone, _ = cone(board, writes, i)
            expected = dict(Card=board[:i] + board[i + 1:],
                            EWR=[c for j,c in enumerate(board) if j not in gone],
                            Repair=repair(task, numbered, waves, writes, i)[0],
                            R0=reconstruct(task, numbered, row, i, False)[0],
                            RD=reconstruct(task, numbered, row, i, True)[0])
            boards = static.edits(api, item, row, *source)
            self.assertEqual(tuple(boards), errors.RULES)
            self.assertEqual(boards, expected)
            category = static.classify(api, item, row, *source)
            self.assertEqual(category, static.structure(row, *source, boards))
            self.assertIn(category, errors.STRUCTURE[:-1])
            result[source] = (category, boards)
        self.assertEqual(before, row)
        return result

    def test_frozen_synthetic_trajectories(self):
        for kind in ("exclusive", "same_title", "distinct_titles", "misleading", "unrelated"):
            for reverse in (True, False):
                view, _ = make(kind, 0, 0, [2,0,1], [1,0,2], reverse, 1)
                item = as_item(view, "opaque", task_type=api.TaskInput)
                self.compare(item, run(api, item))
                args = [(item, 0, dict(triggered_relay=True, score_outcome=False, train_answerer=False))]
                row, = fixed._batch(api, Scripted(), args, 16)
                fixed._record_idle_stages(row)
                self.compare(item, row)

    def test_fixed_idle_and_uneven_deal(self):
        item, _ = timely()

        class SinglePost(Scripted):
            def predict(self, req):
                if req.action.endswith(":answerer"):
                    return "ANSWER: unknown"
                return "VALUE: Alpha" if "Alpha" in req.text else "NONE"

        for count in (3, 27):
            docs = tuple(["Ledger\nAlpha."] + [f"Register {j}\nEmpty." for j in range(1, count)])
            task = replace(item.policy_input(), evidence=docs)
            visible = replace(item, evidence=docs, _task=task)
            args = [(visible, 0, dict(triggered_relay=True, score_outcome=False, train_answerer=False))]
            row, = fixed._batch(api, SinglePost(), args, 16)
            fixed._record_idle_stages(row)
            self.assertEqual([len(w["readers"]) for w in row["waves"]], [16,0,0,0])
            [(kind, edits)] = list(self.compare(visible, row).values())
            self.assertEqual(kind, "other")
            self.assertTrue(all(not cards for cards in edits.values()))

    def test_historical_repair_does_not_revive_original_descendants(self):
        item, row = timely()
        kind, boards = self.compare(item, row)[1,0]
        self.assertEqual(kind, "timely")
        self.assertEqual(values(boards["Repair"]), [(1,1,"Alpha")])
        self.assertEqual(values(boards["RD"]), [(1,1,"Alpha"),(2,2,"Bravo"),(3,3,"Charlie")])
        self.assertEqual(boards["R0"], boards["RD"])
        self.assertEqual(boards["EWR"], [])
        boards["R0"][0]["value"] = "mutated"
        self.assertEqual(boards["RD"][0]["value"], "Alpha")

    def test_seeded_mixed_routes_against_frozen_edits(self):
        rng = Random(20261221)
        alphabet = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India"]
        seen = set()
        for _ in range(150):
            docs = [rng.sample(alphabet, rng.randrange(1,5)) for _ in range(7)]
            calls = {}
            for r, doc in enumerate(docs):
                for w in (1,2,3):
                    if rng.random() < .7:
                        value = rng.choice(doc if rng.random() < .8 else alphabet)
                        calls[w,r] = value if rng.random() < .9 else value.lower()
            entries = self.compare(*generated([" ".join(d) for d in docs], calls, rng.sample(range(7),4)))
            seen.update(category for category, _ in entries.values())
        self.assertEqual(seen, set(errors.STRUCTURE) - {"no_root"})

    def test_later_root_and_leaf(self):
        results = self.compare(*generated(
            ["Alpha", "Alpha Bravo", "Alpha Bravo", "Bravo Charlie"],
            {(1,0):"Alpha", (2,1):"Bravo", (2,2):"Bravo", (3,3):"Charlie"}, (1,2)))
        self.assertEqual(results[2,1][0], "timely")
        self.assertEqual(results[3,3][0], "other")
        self.assertEqual(results[1,0][0], "exclusive")
        self.assertEqual(results[1,0][1]["RD"], [])
        self.assertEqual(values(results[2,1][1]["Repair"]), [(1,0,"Alpha"), (2,2,"Bravo")])

    def test_shared_and_exclusive_can_cooccur(self):
        results = self.compare(*generated(
            ["Alpha", "Bravo", "Alpha Bravo Charlie", "Alpha Delta"],
            {(1,0): "Alpha", (1,1): "Bravo", (2,2): "Charlie", (2,3): "Delta"}))
        self.assertEqual(results[1,1][0], "shared")
        self.assertEqual(results[1,1][1]["Card"], results[1,1][1]["EWR"])
        self.assertEqual(results[1,0][0], "exclusive")
        self.assertEqual(values(results[1,0][1]["EWR"]), [(1,1,"Bravo"), (2,2,"Charlie")])

    def test_delayed_copy(self):
        kind, b = self.compare(*generated(
            ["Alpha", "Bravo", "Alpha Bravo", "Alpha Charlie", "Charlie Delta"],
            {(1,0): "Alpha", (1,1): "Bravo", (2,2): "Alpha", (2,3): "Charlie", (3,4): "Delta"}))[1,0]
        self.assertEqual(kind, "late")
        self.assertEqual(values(b["RD"]), [(1,1,"Bravo"), (2,2,"Alpha")])
        self.assertEqual(len(b["R0"]), 4)

    def test_normalization_and_location(self):
        # Normalized equality rejects the duplicate. Recorded edges require
        # literal equality, so the substitute cannot retain the child.
        kind, b = self.compare(*generated(
            ["Alpha", "Alpha", "Alpha Charlie"],
            {(1,0): "Alpha", (1,1): "ALPHA", (2,2): "Charlie"}, (0,1)))[1,0]
        self.assertEqual(kind, "exclusive")
        self.assertEqual(values(b["RD"]), [(1,1,"ALPHA")])
        # Prior duplicate_value need not have a matching sentence.
        item, row = generated(["Alpha", "Bravo", "Bravo", "Alpha Charlie"],
                              {(1,0): "Alpha", (1,1): "Bravo", (2,2): "Alpha", (2,3): "Charlie"})
        self.assertEqual(row["waves"][1]["readers"][0]["check"], "duplicate_value")
        kind, b = self.compare(item, row)[1,0]
        self.assertEqual(kind, "exclusive")
        self.assertEqual(values(b["RD"]), [(1,1,"Bravo")])

    def test_self_only_and_mixed_priority(self):
        for mixed in (False, True):
            calls = {(1,0): "Alpha", (1,1): "Alpha", (2,1): "Bravo"}
            if mixed:
                calls[2,2] = "Charlie"
            kind, b = self.compare(*generated(
                ["Alpha", "Alpha Bravo", "Alpha Charlie"], calls, (0,1)))[1,0]
            self.assertEqual(kind, "timely" if mixed else "self_only")
            self.assertNotIn((2,1,"Bravo"), values(b["RD"]))
            self.assertIn((2,1,"Bravo"), values(b["R0"]))

    def test_nonposts_and_unseen_slots(self):
        item, row = timely()
        for source in ((1,1), (1,15), (2,15), (4,1)):
            self.assertEqual(static.classify(api, item, row, *source), "no_root")
            with self.assertRaises(ValueError):
                static.edits(api, item, row, *source)

    def test_no_reference_or_score_path(self):
        item, row = timely()
        reduced = {k: row[k] for k in ("problem", "share_count", "width", "waves")}
        reduced["waves"] = [{k: w[k] for k in ("wave", "board_before", "board", "readers")}
                            for w in row["waves"]]

        class VisibleOnly:
            def policy_input(self):
                return item.policy_input()

            def __getattr__(self, key):
                raise AssertionError("raw item access: " + key)

        self.assertEqual(static.classify(api, VisibleOnly(), reduced, 1, 0), "timely")
        self.assertEqual(static.classify(api, item.policy_input(), reduced, 1, 0), "timely")

    def test_drift_rejected(self):
        item, row = timely()
        with self.assertRaises(ValueError):
            static.edits(api, replace(item.policy_input(), supporting=(1,)), row, 1, 0)
        for source in ((0,0), (1,False), (1,-1), (1,16)):
            with self.assertRaises(ValueError):
                static.classify(api, item, row, *source)
        for change in ("links", "response", "order", "post", "prefix"):
            altered = deepcopy(row)
            a, b = altered["waves"][:2]
            if change == "links":
                b["readers"][0]["triggers"] = []
            elif change == "response":
                a["readers"][1]["call"]["text"] = "NONE"
            elif change == "order":
                a["readers"].reverse()
            elif change == "post":
                a["readers"][0]["posted"] = False
            else:
                b["board_before"] = []
            with self.assertRaises(ValueError):
                static.edits(api, item, altered, 1, 0)


if __name__ == "__main__":
    unittest.main()
