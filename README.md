# Do Agent Swarms Know How to Erase the Whiteboard?

**EWR · Erase Whiteboard Agentic RL**

[Quick start](#quick-start) · [Training](#training) · [Code map](#code-map) · [Reproduction guide](REPRODUCE.md)

A reader posts a clue. A teammate follows it and finds the answer. How much credit should the first reader get?

![Readers share clues on a whiteboard. Erasing a clue removes a reply only when it loses its last trigger.](figures/whiteboard.png)

[Overview PDF](figures/whiteboard.pdf) · [Editable slides](figures/whiteboard.pptx)

## Quick start

Download the repository, unpack it and open a terminal in the folder containing this README. With Python 3.10 or newer, run

```bash
python -B reproduce.py
```

This checks the erasure rule, reply chains and learning signals on synthetic problems. It needs only the Python standard library. Look for `PASS. Graph, credit and synthetic relay checks.`

**Reviewers.** To rebuild the numerical analyses, use Python 3.12 and the original **Software** ZIP from the submission. Keep it zipped. Replace the path below with its location and choose a new output directory.

```bash
python -m pip install -r requirements.txt
python -B reproduce.py --software "/path/to/Software.zip" --output rebuilt
```

The runner compares the code with the submitted files, verifies the archive and rebuilds the tables on CPU. The numerical records stay in the review attachment. [Inputs, outputs and troubleshooting](REPRODUCE.md)

## Training

EWR scores a copy of the completed board after erasing a post. A reply disappears when it loses its last trigger. The same rule then applies to its descendants. The fall in the reference answer’s score gives the writer credit.

![Swarm rollout, erasure on a copy of the board, and the policy update shared by readers and answerer.](figures/training.png)

[Training PDF](figures/training.pdf) · [Editable slides](figures/training.pptx)

## Code map

| Question | Start here |
| --- | --- |
| Which replies survive an edit? | [Trigger graph](experiments/analysis/followup/code/swarm/ours_a21.py) · [Finite checks](experiments/checks/check_math.py) |
| How is the policy trained? | [Training loop](experiments/analysis/followup/code/swarm/clean_train.py) · [Credit rules](experiments/extend46/learning/learning46.py) |
| How are equal-sized boards compared? | [Card selection](experiments/analysis/matched/selection.py) · [Replay](experiments/analysis/matched/replay.py) |
| How do the transfer and retraining tests differ? | [Frozen transfer](experiments/analysis/cross/qa/run.py) · [Target training](experiments/analysis/cross/qa/qa36/train.sh) |
| How are single-GPU rates computed? | [Timing and memory budgets](experiments/checks/throughput.py) |
| How are differences tested? | [Paired comparisons](experiments/analysis/cross/qa/qa36/compare.py) · [Pooled corrections](experiments/checks/check_pooled.py) |

The original run labels are `S` for EWR, `F-CS` for Card only and `F-GS` for Group.

---

[Experiment archive](experiments/README.md) · [Historical project notes](ARCHIVE.md)
