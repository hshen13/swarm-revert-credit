"""Rebuild grid.tex from target-trained readouts, using only the standard library.

Each of 32 settings reports three EM percentages (100 * correct / 900)
and the common number of visible cards (total / 900). Check each aggregate
against all three seed totals and the target side of the paired comparison.
Compute means from counts before rounding and check all 96 EM differences.
"""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
QA = HERE.parent / "qa36"
METHODS = ("F-GS", "F-CS", "S")
DOMAINS = ("hotpot", "wiki")
RULES = {"first": "First", "recent": "Recent", "random": "Random", "bm25": "BM25"}
CAPS = (1, 2, 4, 8)
GRID = [(rule, k) for rule in RULES for k in CAPS]


def read(name, digest):
    data = (QA / name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(name)
    return json.loads(data)["datasets"]


def scores(summary, paired):
    bank = {(x["arm"], x["rule"], x["k"]): x for x in summary["means"] + summary["pooled_means"]}
    assert len(bank) == 69
    assert bank == {(x["arm"], x["rule"], x["k"]): x for x in paired["target_means"]}
    totals = {x["k"]: x["target_total"] for x in paired["card_match"]}
    values = {}
    for rule, k in GRID + [("average", None)]:
        n = 900 if k else 14400
        cards = totals[k] if k else 4 * sum(totals.values())
        cells = [f"{cards/n:.2f}"]
        for a in METHODS:
            x = bank[a, rule, k]
            seed = x["per_seed"]
            assert [z["seed"] for z in seed] == [1, 2, 3] and all(z["n"] == n // 3 for z in seed)
            assert x["n"] == n
            correct = sum(z["correct"] for z in seed)
            assert correct == x["correct"] and abs(100 * correct / n - x["em_pct"]) < 1e-10
            assert cards == x["cards_total"] == sum(z["cards_total"] for z in seed)
            assert abs(cards / n - x["cards_mean"]) < 1e-10
            if k:
                assert [z["cards_total"] for z in seed] == [
                    z["cards_total"] for z in bank[METHODS[0], "first", k]["per_seed"]]
            else:
                for key in ("correct", "cards_total", "n"):
                    assert x[key] == sum(bank[a, r, c][key] for r, c in GRID)
            cells.append(f"{100*correct/n:.2f}")
        values[rule, k] = cells
    assert len(summary["grid"]) == 48
    for gap in summary["grid"]:
        left, right = [bank[gap[key], gap["rule"], gap["k"]] for key in ("left", "right")]
        assert left["correct"] - right["correct"] == gap["em_numerator"]
    return values


def render():
    summary = read("summary.json", "bc9c51fd84dfdee69695a2849fa3ed13c87e06d3c054209262f55774ab0a5f0a")
    paired = read("comparison.json", "07ae21d60940615a49e60aa75f80caad2161d63f59f2cba02477a131c6235262")
    grids = [scores(summary[d], paired[d]) for d in DOMAINS]

    def row(label, key):
        return " & ".join([label, *grids[0][key], *grids[1][key]]) + r"\\" + "\n"

    tex = r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{\textbf{HotpotQA}} & \multicolumn{4}{c}{\textbf{2WikiMultiHopQA}}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
View & Cards & Group & Card only & EWR & Cards & Group & Card only & EWR\\
\midrule
"""
    for rule, k in GRID:
        tex += row(f"{RULES[rule]} $k={k}$", (rule, k))
    tex += "\\midrule\n" + row("Mean over limits and rules", ("average", None))
    return tex + r"""\bottomrule
\end{tabular*}
\caption{Matched readout EM (\%) after target training. For each question and seed, the untrained
answerer reads the same number of cards from each team, capped at $k$ or the shortest board length,
whichever is smaller. Cards gives the mean count over 300 questions and three training seeds.
The last row weights all 16 settings equally.}
\label{tab:targetgrid}
\end{table*}
"""


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    (HERE / "grid.tex").write_text(render(), encoding="utf-8", newline="\n")
    print("Verified 32 card means, 96 EM scores, 96 paired gaps and 8 pooled values.")
