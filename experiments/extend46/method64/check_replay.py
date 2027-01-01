"""Compare the derivation's six edits with audit63.replay on synthetic traces.
Run in the project tree. This check exercises the offline edit code, not an LLM.
"""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit63"))
from test_depth63 import example, run as replay
from verify_relay import RULES, run, erase


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    n = 0
    for depth, backup in product(range(1, 6), (False, True)):
        layers = [[(0, "lead", [], True)]]
        if backup:
            layers[0].append((1, "lead", [], False))
        for t in range(1, depth + 1):
            pred = "lead" if t == 1 else f"reply{t-1}"
            layers.append([(t+1, f"reply{t}", [pred], True)])
        row = example(layers)
        reference, rejected = run(1, backup, depth)
        original = row["waves"][-1]["board"].copy()
        for admit in (False, True):
            boards = replay(row, 0, admit)
            assert len(boards) == 3
            for horizon, edited in zip((0, 1, None), boards):
                name, = (r for r,a,h in RULES if (a,h) == (admit,horizon))
                expected = erase(reference, rejected, admit, horizon)
                ids = {"writer": 0, "backup": 1}
                wanted = [(i+1, ids.get(s, i+1), s if i else "lead")
                          for i,s in enumerate(expected) if s is not None]
                actual = [(c["wave"], c["reader"], c["value"]) for c in edited]
                assert actual == wanted, (name, depth, backup, actual, wanted)
                assert original == row["waves"][-1]["board"]
                n += 1
    print(f"PASS {n} ordered-board comparisons, six rules, both backup states, depths 1 to 5")


if __name__ == "__main__":
    check()
