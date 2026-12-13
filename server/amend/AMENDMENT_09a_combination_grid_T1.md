# Amendment 09a: combinations of methods on T1

Addendum to amendment 09, registered before any of these numbers exist. The author asks to try many combinations of methods. Amendment 09 and its pass criteria are unchanged; its cell at B = 16 is the base cell of this grid.

## 0. Scope

T1 only, no training, B = 16, qwen35_9b and gemma4_12b. One runner with switches; one engine load per base for all cells. Timing one task at a time. Cap: 4 GPU-hours, reported separately. Runs after the cells of amendment 09 and before amendment 07c section 1. No WAITING_APPROVAL; questions go to QUESTIONS.md.

## 1. Switches (the level of amendment 09 is marked *)

| Switch | Levels |
|---|---|
| board | on*: readers of every wave read the board. off: one wave only, readers never see other cards; the answerer reads the cards |
| check | quote*: the machine-run check of amendment 09. none: every card that is not `NONE` is posted |
| reader | short*: 64 tokens, no reasoning before the card. think: up to 192 tokens, brief reasoning and then the card |
| answerer | early*: from wave 2 on, may end the task, 32 tokens, no reasoning. final: all waves run (stop when a wave posts nothing new, at most 4), then one answerer with up to 256 tokens of reasoning before the answer |
| attempts | 1*: 16 shares, one reader each. 2: 8 shares, two readers each, every passing card posted. 4: 4 shares, four readers each |
| plan | none*. hops: one plan call (at most 96 tokens) writes the sub-questions in order; readers and answerer see them |
| probe | off*. on: a card that passes the machine check is posted only if the probe of amendment 07 (question (a), s0 >= 0.5) accepts it |
| vote | off*. on: the answering step runs five answerer sequences in the same batch and takes the majority after `qa_normalize`; ties go to the first |

## 2. Cells

Selection items: T1 development items 51 to 100 (the items of amendment 09).

1. **Full factorial** over board, check, reader, answerer: 16 cells (the cell with all starred levels is the base cell of amendment 09; do not run it twice).
2. **One switch at a time** from the base cell: attempts = 2, attempts = 4, plan = hops, probe = on, vote = on. Five cells.
3. **Two fixed combinations**: "accuracy" = board on, check quote, probe on, reader think, answerer final, attempts 2, plan hops, vote on. "speed" = the base cell with plan none and reader cap 48.
4. **Best of each**: after 1 and 2, take for every switch the level with the higher EM over the cells that contain it (ties: lower median seconds), and run that combination if it is not already a cell.

Prompts for every level are written once and frozen before the first run of the grid.

## 3. Selection and confirmation

- Selected cell, per base: among cells whose median seconds per task is not above that of reference (b), the highest EM; ties by lower median seconds. Also name the cell with the highest EM regardless of time.
- Confirmation items: T1 development items 101 to 200. Run, for each base: the base cell, the selected cell, the highest-EM cell, and the three reference rows of amendment 09 section 3 (seconds for reference (c) on the first 20 items). Nothing is chosen on the confirmation items.

## 4. Report (`SMOKE_V3_REPORT.md`, section "Combinations")

- One row per cell: switch levels, EM, F1, median and mean seconds per task, critical-path tokens, waves, cards posted, share of hop facts on the board by hop position.
- From the factorial: main effect of each of the four switches on EM and on seconds, and the six two-way interactions, with paired bootstrap intervals over tasks.
- The EM-against-seconds scatter of all cells with the one-agent curve (a), (b), (c), and the list of cells not dominated by another cell or by the curve.
- The confirmation table, with the two readings of amendment 09 section 4 item 7 and the EM that 1.5 times reference (b) would be.

## 5. Unchanged rules

As amendment 09 section 7.
