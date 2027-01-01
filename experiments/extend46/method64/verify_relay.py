"""Exact check of the idealized relay, not an experiment on trained models.

Python 3 standard library. One writer controls a binary decision. Other actors
and the terminal-only payoff are fixed. Depth counts edges after the lead.
"""
from fractions import Fraction as Q
from itertools import product

# name, reconsider a rejected duplicate, maximum number of waves to propagate
RULES = (
    ("Card only", False, 0), ("R0", True, 0),
    ("one wave", False, 1), ("one wave + backup", True, 1),
    ("EWR", False, None), ("RD", True, None),
)


def run(write, backup, depth):
    """Every reply is from another reader and accepts either eligible source."""
    board = ["writer" if write else "backup" if backup else None]
    rejected = bool(write and backup)
    for wave in range(1, depth + 1):
        board.append(f"reply{wave}" if board[-1] is not None else None)
    return board, rejected


def erase(original, rejected, admit, horizon):
    """The static edit keeps replies beyond the selected horizon unchanged."""
    board = original.copy()
    if board[0] == "writer":
        board[0] = "backup" if admit and rejected else None
        for wave in range(1, len(board)):
            if horizon is not None and wave > horizon:
                break
            if board[wave - 1] is None:
                board[wave] = None
    return board


def check(p, q, v, depth):
    def value(board):
        return v if board[-1] is not None else Q(0)

    forced = [Q(0), Q(0)]
    mean = grad = Q(0)
    scores = {rule: Q(0) for rule, _, _ in RULES}
    for x, z in product(range(2), repeat=2):
        prob_z = q if z else 1 - q
        prob = (p if x else 1 - p) * prob_z
        board, rejected = run(x, z, depth)
        y = value(board)
        forced[x] += prob_z * y
        mean += prob * y
        grad += prob * (x - p) * y
        without, _ = run(0, z, depth)
        for rule, admit, horizon in RULES:
            edited = erase(board, rejected, admit, horizon)
            if rule == "RD":
                assert edited == without
            if not x:
                assert edited == board
            scores[rule] += prob * (x - p) * (y - value(edited))

    assert mean == v * (p + (1 - p) * q)
    assert forced[1] - forced[0] == (1 - q) * v
    assert grad == p * (1 - p) * (forced[1] - forced[0])
    assert scores["Card only"] == scores["R0"] == 0
    assert scores["RD"] == grad
    assert scores["EWR"] == p * (1 - p) * v
    assert scores["EWR"] - grad == p * (1 - p) * q * v
    assert scores["one wave"] == (scores["EWR"] if depth == 1 else 0)
    assert scores["one wave + backup"] == (grad if depth == 1 else 0)
    # Check the payoff difference at one strictly higher sending probability.
    new_p = (p + 1) / 2
    gain = new_p * forced[1] + (1 - new_p) * forced[0] - mean
    assert gain == (new_p - p) * (1 - q) * v
    assert (gain > 0) == (q < 1)
    return forced[1] - forced[0], grad, scores


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all assertions are active")
    count = 0
    for i, j, k, depth in product(range(1, 10), range(11), (1, 2, 3), range(1, 6)):
        check(Q(i, 10), Q(j, 10), Q(k, 2), depth)
        count += 1
    print(f"PASS {count} parameter settings, {4 * count} enumerated states")
    print("p=1/2, v=1, depth=3. Exact expectations, not trained-model results.")
    print("q | marginal value | gradient | Card only | EWR | R0 | RD")
    for q in (Q(0), Q(1, 2), Q(1)):
        delta, gradient, scores = check(Q(1, 2), q, Q(1), 3)
        print(q, delta, gradient, *(scores[r] for r in ("Card only", "EWR", "R0", "RD")), sep=" | ")
