# Amendment 07b: widths 2, 4, 8 and 16

Addendum to amendments 07, 07a and 08, registered before any number of them exists. Where it differs from them, this file wins. Reason: the author asks for the usual ladder of widths, 2, 4, 8 and 16, in place of a single width of 10.

## 1. Widths

- B is the number of attempt sequences that every part round of I6 runs as one batch. B takes the values 2, 4, 8 and 16. The value 10 of amendment 07a is withdrawn.
- The plan may have up to B parts (K <= B). On T1, where the task fixes the number of parts, a width smaller than that number is not run.
- Slot assignment is the rule of amendment 07a section 1 with 10 replaced by B.
- The headline width is 16. The other three widths give the width curve.

## 2. What runs in the smoke

- Cells S2 (protocol) and S5 (two training updates) of amendments 07 and 07a, and the I6 cell of amendment 08: B = 16.
- Width curve: on qwen35_9b x T1 only, cell S2 also at B = 2, 4 and 8 (those widths that are at least the number of evidence shares), same items. Report accuracy, tokens per second and seconds per task against B, next to the single-agent reference row and next to the prediction `K / (g*E[R] + sigma)` with the measured g of each width.
- Stage 2 will run all four widths; that is not part of this smoke.

## 3. Caps

Unchanged: 11 GPU-hours for amendment 07 with its addenda, 4 for amendment 08. If B = 16 makes a cell exceed its share, finish the cells in the order of amendment 07 section 0, stop at the cap and list what is left.
