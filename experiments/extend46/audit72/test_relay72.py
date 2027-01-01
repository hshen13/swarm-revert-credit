"""No model, tokenizer, network, partition or evaluation data. Run with -B."""
from copy import deepcopy
from dataclasses import replace
import unittest

import relay72 as r


class ReceiverControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = r.exercise()["protocols"]
        cls.panels, cls.targets = r.panels("same_title", 1, 2, True, "natural")

    def test_complete_inventory(self):
        self.assertEqual(set(self.results), {"natural", "fixed_readout_w4"})
        self.assertEqual(self.results["natural"], self.results["fixed_readout_w4"])
        total = 0
        for by_kind in self.results.values():
            self.assertEqual(set(by_kind), {"exclusive", "same_title"})
            for data in by_kind.values():
                self.assertEqual(set(data["cells"]), {"mediator", "terminal"})
                for panel in data["cells"].values():
                    self.assertEqual(set(panel), {"native", "both", "board", "instruction", "neither"})
                    total += panel["native"]["assigned"]
                    for name, cell in panel.items():
                        self.assertEqual((cell["assigned"], cell["triplets"]), (54, 18))
                        self.assertEqual(cell["best_deterministic_count"], 18 if name == "neither" else 54)
                        self.assertEqual(cell["first_row_correct"], 18)
                        self.assertEqual(cell["first_row_constant"], 18)
                        self.assertEqual(cell["first_row_all_correct"], 0)
                        for rule, sees in (
                            ("board_lookup", name in ("native", "board", "both")),
                            ("instruction_lookup", name in ("native", "instruction", "both")),
                            ("either_lookup", name != "neither"),
                            ("citation_lookup", name == "native"),
                        ):
                            self.assertEqual(cell[rule+"_correct"], 54 if sees else 0)
                            self.assertEqual(cell[rule+"_all_correct"], 18 if sees else 0)
                            self.assertEqual(cell[rule+"_abstentions"], 0 if sees else 54)
        self.assertEqual(total, 216*2)

    def test_mask_is_surgical_and_no_side_channel(self):
        for role, triplet in self.panels.items():
            self.assertEqual(len({r.rc.pe.digest(r.asdict(t["neither"])) for t in triplet}), 1)
            self.assertEqual(len(set(self.targets[role])), 3)
            for t in triplet:
                base = t["native"]
                for q in t.values():
                    self.assertEqual(replace(q, text=base.text), base)
                    self.assertEqual(len(q.text.encode("utf8")), len(base.text.encode("utf8")))
                def diff(left, right):
                    return {i for i,(a,b) in enumerate(zip(t[left].text, t[right].text, strict=True)) if a != b}
                board = diff("neither", "board")
                cue = diff("neither", "instruction")
                self.assertTrue(board and cue and board.isdisjoint(cue))
                self.assertEqual(board, diff("instruction", "both"))
                self.assertEqual(cue, diff("board", "both"))
                self.assertEqual(board | cue, diff("neither", "both"))
                self.assertNotEqual(t["native"].text, t["both"].text)
                # Original citation lookup genuinely needs a citation, even if the
                # arrow and trigger already provide the selector independently.
                self.assertEqual(r.respond(t["both"], "citation_lookup"), "NONE")

    def test_single_channel_parsers_ignore_other_input(self):
        for row in self.panels["terminal"]:
            q = row["both"]
            head, _, rest = q.text.partition(r.LOCAL)
            evidence, _, tail = rest.partition(r.START)
            no_board = replace(q, text="unused" + r.LOCAL + evidence + r.START + tail)
            no_trigger = replace(q, text=head + r.LOCAL + evidence + r.START + "unused")
            self.assertEqual(r.respond(no_board, "instruction_lookup"), r.respond(q, "instruction_lookup"))
            self.assertEqual(r.respond(no_trigger, "board_lookup"), r.respond(q, "board_lookup"))
            self.assertNotEqual(r.respond(q, "board_lookup"), "NONE")
            self.assertNotEqual(r.respond(q, "instruction_lookup"), "NONE")

    def test_fail_closed(self):
        for fault in ("seed", "role", "budget", "leaked_citation", "blind_id", "metadata",
                      "conflict", "second_signal", "dropped", "wrong_rotation", "missing"):
            t = deepcopy(self.panels["terminal"])
            row = t[0]
            q = row["instruction"]
            native = row["native"]
            original = r.split(native.text)[3]
            other = r.split(t[1]["native"].text)[3]
            if fault == "seed": row["instruction"] = replace(q, seed=q.seed+1)
            if fault == "role": row["board"] = replace(q, action="wave:3:reader:1")
            if fault == "budget": row["instruction"] = replace(q, cap=q.cap+1)
            if fault == "leaked_citation":
                row["instruction"] = replace(q, text=q.text.replace(r.MASK, original, 1))
            if fault == "blind_id": row["neither"] = replace(row["neither"], problem="changed")
            if fault == "metadata": row["both"] = replace(row["both"], input_ids=[0])
            if fault == "conflict":
                x = row["both"]
                row["both"] = replace(x, text=x.text.replace(r.START+original, r.START+other))
            if fault == "second_signal": row["instruction"] = row["both"]
            if fault == "dropped": t.pop()
            if fault == "wrong_rotation": t[1] = t[0]
            if fault == "missing": del t[0]["both"]
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                r.validate(t)


if __name__ == "__main__":
    unittest.main()
