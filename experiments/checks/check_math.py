"""Offline finite checks of EWR's path, score and gradient identities.

Run with python -B check_math.py. Uses only the standard library. The scoring
and gradient examples below are synthetic, not experimental observations.
"""
import ast
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import exp, isclose, log, prod
from pathlib import Path


def recorded_graph_functions():
    # Compile only these two definitions, never the training module or imports.
    path = (Path(__file__).resolve().parents[1] /
            "analysis/followup/code/swarm/ours_a21.py")
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == "dca6170cf8ba6332dc73dd5f5688b49d771120ed07b635c6f7eeb9afb52219c4"
    names = {"trigger_parents", "cone"}
    definitions = [fn for fn in ast.parse(raw, filename=str(path)).body
                   if isinstance(fn, ast.FunctionDef) and fn.name in names]
    assert len(definitions) == 2 and {fn.name for fn in definitions} == names
    tree = ast.Module(body=definitions, type_ignores=[])
    env = {"defaultdict": defaultdict}
    exec(compile(tree, str(path), "exec"), env)
    print("ours_a21.py SHA-256", sha256(raw).hexdigest())
    return env["trigger_parents"], env["cone"]


def check_graphs():
    trigger_parents, cone = recorded_graph_functions()
    waves = [(0, 1), (2, 3), (4, 5), (6, 7)]
    vertices = set(range(8))
    board = [dict(wave=i // 2 + 1, reader=i, value=f"v{i}") for i in range(8)]
    choices = [({a}, {b}, {a, b}) for a, b in waves[:-1] for _ in range(2)]
    candidates = [set(i for i in vertices if mask & (1 << i)) for mask in range(256)]
    # Enumerate all node sequences independently of the deletion recurrence.
    possible = [path for length in range(1, 5) for path in product(*waves[:length])]
    graphs = paths = roots = checks = 0
    for incoming in product(*choices):
        graphs += 1
        parents = dict(enumerate(incoming, 2))
        writes = {}
        for child, sources in parents.items():
            wave = board[child]["wave"]
            values = [board[i]["value"] for i in sorted(sources)]
            writes[wave, child] = {"triggers": values}
            assert trigger_parents(board, waves[wave - 2], wave, child, values) == sources

        routes = [path for path in possible
                  if all(a in parents[b] for a, b in zip(path, path[1:]))]
        paths += len(routes)
        # Independently enumerate every locally valid subboard, including {}.
        valid = [kept for kept in candidates
                 if all(child not in kept or sources & kept
                        for child, sources in parents.items())]
        for m in range(8):
            roots += 1
            gone, shared = cone(board, writes, m)
            survivors = vertices - gone
            reachable = {path[-1] for path in routes if m not in path}
            assert survivors == reachable, (parents, m, gone, reachable)
            checks += len(vertices)
            assert survivors in valid and m not in survivors
            assert all(kept <= survivors for kept in valid if m not in kept)
            assert bool(gone - {m}) == any(p == {m} for p in incoming)
            assert shared == {j for j, p in parents.items()
                              if j in survivors and p & gone and p - gone}

    assert (graphs, roots, checks) == (729, 5832, 46656)
    # Two simultaneous authors may write the same value. Only a different
    # reader in the immediately previous wave can trigger the current call.
    repeated = [dict(reader=r, value="x", wave=w) for r, w in [(0, 1), (1, 1), (2, 2)]]
    assert trigger_parents(repeated, [0, 1, 2], 2, 0, ["x"]) == {1}
    assert trigger_parents(repeated, [0, 1, 2], 2, 3, ["x"]) == {0, 1}
    print(f"Paths: {graphs} DAGs, {paths} valid paths before deletion, "
          f"{roots} root deletions, {checks} node checks. "
          "Largest subset, sole trigger, shared replies and duplicate values passed.")


def check_scores():
    # Three distinct sequences A, AB and C. A and AB overlap without an EOS.
    # Rows hold p(A), p(B|A), p(C), with unused mass for other tokens.
    profiles = [(F(3, 4), F(2, 3), F(1, 8)), (F(1, 2), F(1, 2), F(1, 4)),
                (F(1, 4), F(3, 4), F(1, 2))]
    terms = [((a,), (a, b), (c,)) for a, b, c in profiles]
    events = Counter()
    # Bits indicate eligibility on the single-post and recursive boards.
    for flags in product(range(4), repeat=3):
        U = {j for j, f in enumerate(flags) if f & 1}
        V = {j for j, f in enumerate(flags) if f & 2}
        for before, after in product(terms, repeat=2):
            qs, qd = [tuple(map(prod, row)) for row in (before, after)]
            s = sum(qs[j] for j in U)
            d = sum(qd[j] for j in V)
            lost = sum(qs[j] for j in U - V)
            kept = sum(qs[j] - qd[j] for j in U & V)
            new = sum(qd[j] for j in V - U)
            assert s - d == lost + kept - new
            ratios = sum(float(qs[j]) * (1 - exp(sum(log(float(y / x))
                         for x, y in zip(before[j], after[j])))) for j in U & V)
            assert isclose(float(kept), ratios, abs_tol=1e-14)
            if V - U:
                events["repair extension"] += 1
                continue
            events["EWR"] += 1
            assert V <= U and lost >= 0 and s - d == lost + kept
            full = F(7, 8)
            assert (full - d) - (full - s) == lost + kept
            assert V or s - d == s >= 0
            assert (d > s) == (-kept > lost)
            if s < d:
                assert any(qd[j] > qs[j] for j in V)
            events["negative" if s < d else "positive" if s > d else "zero"] += 1
            events["score above one"] += int(max(s, d) > 1)
    assert events["EWR"] == 243 and events["repair extension"] == 333
    assert all(events[k] for k in ("negative", "positive", "zero", "score above one"))
    print("Score decomposition (synthetic):", dict(events))


def check_bias():
    # Enumerate both actions. The second reader is fixed conditional on history.
    cases = Counter()
    for p in (F(1, 8), F(1, 2), F(7, 8)):
        phi = log(float(p / (1 - p)))
        for v, u, w in product((F(0), F(1, 2), F(1)), repeat=3):
            # probability, factual score, edited baseline, logit score gradient
            actions = ((p, v, u, 1 - p), (1 - p, w, w, -p))
            mu = sum(prob * b for prob, _, b, _ in actions)
            truth = sum(prob * reward * z for prob, reward, _, z in actions)
            estimate = sum(prob * (reward - b) * z for prob, reward, b, z in actions)
            bias = -sum(prob * (b - mu) * z for prob, _, b, z in actions)
            assert sum(prob * z for prob, _, _, z in actions) == 0
            assert truth == p * (1 - p) * (v - w)
            assert estimate == p * (1 - p) * (v - u)
            assert estimate - truth == bias == p * (1 - p) * (w - u)
            assert (bias == 0) == (w == u)
            cases["zero" if not bias else "positive" if bias > 0 else "negative"] += 1

            def objective(logit):
                post = 1 / (1 + exp(-logit))
                return post * float(v) + (1 - post) * float(w)

            eps = 1e-5
            numerical = (objective(phi + eps) - objective(phi - eps)) / (2 * eps)
            assert isclose(numerical, float(truth), abs_tol=2e-10)
    assert sum(cases.values()) == 81 and len(cases) == 3
    print("Gradient bias and central differences (synthetic):", dict(cases))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit('Enable assertions.')
    if not __debug__:
        raise RuntimeError("Assertions are required. Run python -B check_math.py without -O.")
    check_graphs()
    check_scores()
    check_bias()
    print("PASS")

