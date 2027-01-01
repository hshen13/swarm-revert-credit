"""Synthetic CPU checks only. No trained model, real tasks, receipts or server paths."""
from hashlib import sha256
import itertools
import json
import math
import unittest
import depth63 as d


class Fixture:
    @staticmethod
    def hands_for(q):
        return [[] for _ in range(16)]

    @staticmethod
    def card(text, reader, hand, docs, history, accepted):
        if any(c["value"] == text for c in history + accepted):
            return "duplicate_value", None
        return "posted", dict(reader=reader, value=text, key="k", sentence=text)

    @staticmethod
    def norm(text):
        return text.lower()

    @staticmethod
    def policy_text(q, board, final):
        assert final
        return repr(d.visible(board))

    @staticmethod
    def digest(obj):
        return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class Prompts:
    def __init__(self):
        self.tokenizer = self

    def aliases(self, names):
        return [[s] for s in names]

    def encode(self, s, **kw):
        return list(s.encode())


def item(wave, reader, value):
    return dict(reader=reader, value=value, key="k", sentence=value, share=reader, wave=wave)


def example(layers):
    waves, board = [], []
    for t, layer in enumerate(layers, 1):
        calls = []
        for r, value, links, original in layer:
            calls.append(dict(reader=r, triggers=links, posted=original,
                              check="posted" if original else "duplicate_value", call=dict(text=value)))
            if original:
                board.append(item(t, r, value))
        waves.append(dict(wave=t, readers=calls, board=board[:]))
    return dict(waves=waves)


def run(row, i, repair):
    return [d.replay(Fixture, row, {"evidence":[]}, i, repair, k) for k in (0, 1, None)]


def add_view(cat, board):
    prefix = cat.prompts.encode(cat.v.policy_text(cat.q, board, final=True))
    indices = []
    for suffix in cat.suffixes:
        h = sha256(json.dumps([prefix, suffix], separators=(",",":")).encode()).hexdigest()
        indices.append(len(cat.flat))
        cat.flat.append(dict(inputs_sha256=h, prompt_tokens=len(prefix), completion_tokens=len(suffix),
                             tokens=[-1.0]))
    cat.add(board, indices)
    return indices


class DepthTest(unittest.TestCase):
    def test_four_waves(self):
        totals = {k:0 for k in d.STATES}
        for masks in itertools.product((1,2,3), repeat=6):
            layers = [[(0,"0",[],True), (1,"1",[],True)]]
            for k in (2,4,6):
                layers.append([(j,str(j),[str(k-2+t) for t in range(2) if masks[j-2] & (1 << t)],True)
                               for j in (k,k+1)])
            row = example(layers)
            board = row["waves"][-1]["board"]
            # Independent propagation by intersections of the original parent cut sets.
            cuts = [{0}, {1}]
            for j, mask in enumerate(masks, 2):
                parents = [cuts[(j//2-1)*2+t] for t in range(2) if mask & (1 << t)]
                cuts.append({j} | set.intersection(*parents))
            for i, root in enumerate(board):
                zero, one, full = run(row, i, False)
                self.assertEqual([zero, one, full], run(row, i, True))
                self.assertEqual(zero, board[:i]+board[i+1:])
                self.assertEqual(full, [c for j,c in enumerate(board) if i not in cuts[j]])
                self.assertEqual(one, [c for c in board if c in full or c["wave"] > root["wave"]+1])
                state, lost, metrics = d.structure(board, i, one, full)
                self.assertEqual(len(lost), len(zero)-len(full))
                self.assertEqual(metrics["later_lost"], len(one)-len(full))
                totals[state] += 1
        self.assertEqual(sum(totals.values()), 5832)
        self.assertTrue(all(totals.values()))

    def test_readmission_and_self_trigger(self):
        for reader in (1,2):
            row = example([[(0,"x",[],True),(reader,"x",[],False)],
                           [(1,"y",["x"],True)], [(3,"z",["y"],True)]])
            _, h1, hard = run(row,0,False)
            r0, r1, rd = run(row,0,True)
            self.assertEqual([x["value"] for x in h1], ["z"])
            self.assertFalse(hard)
            self.assertEqual(r1 == rd == r0, reader != 1)
            self.assertEqual(d.structure(row["waves"][-1]["board"],0,r1,rd)[0],
                             "deep" if reader == 1 else "none")

    def test_late_duplicate(self):
        row = example([[(0,"x",[],True),(1,"p",[],True)],
                       [(2,"y",["x"],True),(3,"q",["p"],True)],
                       [(4,"z",["y"],True)],
                       [(5,"z",["z"],False),(6,"w",["z"],True)]])
        _, r1, rd = run(row,0,True)
        self.assertEqual([c["value"] for c in r1], ["p","q","z","w"])
        self.assertEqual([c["value"] for c in rd], ["p","q"])
        # A valid independent trigger allows a duplicate after deeper erasure.
        row["waves"][2]["readers"].append(dict(reader=7, triggers=["q"], posted=True,
                                                check="posted", call=dict(text="t")))
        row["waves"][-1]["board"].insert(-1, item(3,7,"t"))
        row["waves"][-1]["readers"][0]["triggers"] = ["t"]
        _, r1, rd = run(row,0,True)
        self.assertEqual([c["value"] for c in rd], ["p","q","t","z"])
        self.assertTrue(d.structure(row["waves"][-1]["board"],0,r1,rd)[2]["changed_insertions"])

    def test_identification(self):
        cat = d.Catalog(Fixture, Prompts(), {}, ["z","p"], [])
        one, full = [item(3,1,"z")], []
        keys = add_view(cat,full)
        self.assertEqual(cat.lookup(one), ("missing",None))
        result = d.compare(cat,.25,one,full,keys)
        self.assertEqual((result["missing"],result["matched"],result["changed"]), (1,0,0))
        self.assertEqual(cat.lookup([item(1,0,"unmatched")]), ("missing",None))
        added = add_view(cat,[item(3,7,"z")])
        self.assertEqual(cat.lookup(one), ("visible_only",math.exp(-1.0)))
        result = d.compare(cat,.25,one,full,keys)
        self.assertEqual((result["sign_flip"],result["positive"],result["gt_1em3"]), (1,1,1))
        self.assertFalse(result["exact_changed"])
        cat.add(one,added)
        self.assertEqual(cat.lookup(one)[0], "exact")
        self.assertTrue(d.compare(cat,.25,one,full,keys)["exact_changed"])
        cat.flat[added[-1]]["inputs_sha256"] = "0"*64
        with self.assertRaises(AssertionError):
            cat.lookup(one)

    def test_pooled_counts(self):
        row = example([[(0,"x",[],True)],[(1,"y",["x"],True)],[(2,"z",["y"],True)]])
        _, one, full = run(row,0,False)
        state, _, counts = d.structure(row["waves"][-1]["board"],0,one,full)
        cat = d.Catalog(Fixture,Prompts(),{},["z"],[])
        counts.update(d.compare(cat,0.0,one,full,add_view(cat,full)))
        entries = [("q", (arm,"ep"), {k:(state,counts) for k in ("hard","rd")}) for arm in ("R0","RD")]
        info = d.summary(entries,2)
        self.assertEqual(info["hard_to_rd"]["deep__deep"], dict(roots=2,rollouts=2,questions=1))
        self.assertEqual(info["rd"]["all"]["questions"]["missing"], 1)
        self.assertEqual(info["rd"]["none"]["counts"]["matched"], 0)


if __name__ == "__main__":
    unittest.main()
