# A cooperative allocation diagnostic using Deal or No Deal contexts

## Source and scope

The source is the [self-play context file](https://github.com/facebookresearch/end-to-end-negotiator/blob/bbb93bbf00f69fced75d5c0d22e855bda07c9b78/src/data/negotiate/selfplay.txt) in Facebook AI Research's [end-to-end-negotiator repository](https://github.com/facebookresearch/end-to-end-negotiator/tree/bbb93bbf00f69fced75d5c0d22e855bda07c9b78). The repository carries [CC BY-NC 4.0](https://github.com/facebookresearch/end-to-end-negotiator/blob/bbb93bbf00f69fced75d5c0d22e855bda07c9b78/LICENSE). Retain attribution, license information and a description of changes for noncommercial reuse. See the [license terms](https://creativecommons.org/licenses/by-nc/4.0/).

Mike Lewis, Denis Yarats, Yann Dauphin, Devi Parikh and Dhruv Batra. 2017. [Deal or No Deal? End-to-End Learning of Negotiation Dialogues](https://aclanthology.org/D17-1259/). EMNLP, pp. 2443–2453. DOI 10.18653/v1/D17-1259.

We preserve the public numeric contexts, select a structured subset and replace the original bargaining protocol with cooperative allocation. The agents share an objective. Two reporters send information to an allocator. This is an adaptation of public self-play inputs, without dialogue transcripts, human choices or new training. Scores measure allocation on the selected contexts. They cannot be compared directly with original negotiation results.

## Offline replay

Use Python 3.10 or later with the standard library only. Place the [raw source file](https://raw.githubusercontent.com/facebookresearch/end-to-end-negotiator/bbb93bbf00f69fced75d5c0d22e855bda07c9b78/src/data/negotiate/selfplay.txt) beside build.py as selfplay.txt, retaining the original line endings. Its SHA-256 is 05b7d66c309617f0f1a5562ab8c1d2de933e712a4c8419fd924f4a2c899ab3aa.

    python -B build.py
    python -B test_team.py -v

The builder writes absent outputs and checks any existing outputs byte for byte. It refuses conflicting files. The independent tests check source identity, legal allocations, maximizing utilities, tie exclusions, the complete block design, maximum packing size, view-only success ceilings and deliberate label, duplicate and ID corruption. They do not import the builder or require a model. All JSON files are ASCII with LF newlines. The selected labels have SHA-256 cb9c38a7c3e040802b1b2294226fc1574b031a089179c47eb6fc844b6916d779.

## Data boundaries

The transport ID is a shuffled integer from 0 to 255. It joins records for bookkeeping only. It must never appear in a prompt or determine any agent's random choices.

| Relative file | Contents | Intended use |
|---|---|---|
| data/public.jsonl | id, counts | The allocator sees counts and the allowed messages. |
| data/A.jsonl | id, counts, values | A sees counts and only A's values. |
| data/B.jsonl | id, counts, values | B sees counts and only B's values. |
| sealed/labels.jsonl | id, block, cell, counts, a, b, optimal, u_a, u_b, product, source_line | Offline scoring and provenance after predictions are frozen. |
| sealed/manifest.json | Source and file digests, dimensions, selection ledger | Offline verification. |

The builder separates fields into files. It cannot enforce process isolation. For inference expose only the required input views, never the raw source, builder, test fixtures, sealed files, order metadata or partner values. A reporting agent gets its own inventory and values. To preserve identical inputs, cache a single decision per identical visible observation or use reproducible deterministic decoding. Control all other channels including role prompts, message order, context across cases and randomness. The generator, validator and allocator should have no way to condition on hidden values or labels except through the designated messages. Seal decisions before reading the scoring records. Any model or scoring failure remains in the denominator.

## Construction

Adjacent source lines form an ordered pair. Each lists quantity and unit value alternately for books, hats and balls. Both parties see the same quantities. Each side values all goods together at 10. With quantities c and values a and b, the allocation x gives x to A and c−x to B. Score an allocation by the integer product (a·x)(b·(c−x)) with zero disagreement utility. The primary binary target is the unique maximizing x. A valid allocation uses three integers satisfying 0 ≤ xᵢ ≤ cᵢ. The label source_line points to A's original one-based line. B's record follows immediately.

The pinned file has 8,172 lines, 4,086 distinct ordered scenarios and 2,215 distinct scenarios if roles are interchangeable. Of the ordered scenarios, 3,625 have a unique maximum. For each inventory we choose two A types and two B types. All four private vectors must differ. The four directed pairings must already occur in the source, and their unique maximizing allocations must all differ. This yields 12,375 candidates, or 6,210 distinct sets of four private types.

Each vertex is an inventory and a valuation vector, independent of role. Candidates using the same four vertices are equivalent for disjoint packing. We retain the lowest SHA-256 priority of the ASCII representation of the inventory and the ordered quadruple. We then solve the disjoint packing exactly for each inventory by branching on the least available private type. The independent verifier checks that no larger packing exists by constructing candidates from their diagonals and searching in a separate, static vertex order. The maximum under these constraints is 64 blocks with 256 cases across 20 inventories. The cells within each block are A0/B0, A0/B1, A1/B0 and A1/B1 in lexicographic order. No complete pair recurs across blocks, even under role reversal. No new value pair is formed.

Each private (counts, values) view appears twice within one block against different partners and never in another block or another role. Counts alone recur. Values alone can also recur with different quantities. The 256 complete views across roles use 123 distinct valuation vectors if quantities are ignored. The three item categories have fixed meanings. If item names were ignored and permutations merged, the 256 ordered scenarios would reduce to 192 equivalence classes, or 161 with role reversal also allowed. The selection guarantees no repeated ordered or role-reversed context under the fixed item names. It does not establish independence under arbitrary relabeling, absence of pretraining exposure or generalization to unscreened input pairs.

## What the communication bound establishes

Within a uniformly weighted block, four different maximizing allocations share a public inventory. A fixed counts-only choice is right at most once. With all of A's information but none of B's, two indistinguishable cases require different choices for each A view. Hence performance cannot exceed two out of four. The same argument holds for B. Randomness independent of the hidden case preserves these bounds in expectation. These are bounds on exact optimal-allocation accuracy, not product value or human bargaining success.

On all 256 cases, a decision rule using only the inventory, without access to block identity, can get at most 55 correct (21.48%) by taking the most frequent maximizing allocation for each inventory. With either full private view alone the ceiling is 128/256 (50%). An exhaustive solver with both views gets 256/256. These are information bounds computed from the design. Actual policy behavior must be measured separately. An observed improvement for two reports over a single report should be interpreted with these constraints and with a centralized full-information control.
