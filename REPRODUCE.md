# Reproducing the whiteboard experiments

[Overview](README.md) · [Runner](reproduce.py) · [Dependencies](requirements.txt)

## Choose a check

| Goal | Input | Command from the repository root |
| --- | --- | --- |
| Check the erasure mechanism | Python 3.10+ | `python -B reproduce.py` |
| Check one-hop and recursive edits | Python 3.10+ | `python -B experiments/extend46/audit63/test_depth63.py` |
| Verify the synthetic relay | Python 3.10+ | `python -B experiments/extend46/method64/check_replay.py` |
| Rebuild numerical analyses | Python 3.12, NumPy, submitted software | `python -B reproduce.py --software Software.zip --output rebuilt` |
| Recompute the pooled Holm corrections only | Python 3.12, submitted software | `python -B experiments/checks/check_pooled.py Software.zip pooled.json` |

## Run the numerical checks

1. Save the **Software** attachment from the submission. Use the original ZIP, even if you have already extracted it. The repository download contains the code. The submission attachment supplies the numerical inputs.
2. Open a terminal in the repository root. In a Python 3.12 environment run `python -m pip install -r requirements.txt`. The tested version is NumPy 2.5.2.
3. Pass the path to the downloaded attachment as `--software`. Use quotes around paths that contain spaces. Choose a fresh directory for `--output`. Omitting that option runs the checks in temporary storage.
4. Check for the final message `PASS. Checked the individual (240) and frozen aggregate (30) test families.` The saved analyses include CSV and LaTeX tables plus `pooled.json`.

The runner verifies the ZIP digest, compares the Python and shell sources byte for byte and runs the submitted entry point in an isolated temporary folder. After dependencies are installed the checks run offline. CPU time varies by machine. Keep assertions enabled and leave `PYTHONOPTIMIZE` unset.

Expected SHA-256 of the Software attachment

```text
ce3f8e364654c017b610dfccc314118ab53af889506c8019f5a7f59f1d7290cf
```

If the digest differs, check that you downloaded **Software** rather than **PDF Source Files** or a ZIP of this repository. Repacking changes the digest. If a source file differs, use the original checkout with its line endings intact.

## Read the results

**Live search.** Each trained team uses its own answerer. The comparison with Group measures the combined effect of changes in the writers and the answerer. Compare EWR with Card only to isolate the additional recursion rule.

**Replay.** A common answerer reads saved boards. Matched replay uses the same selection rule and visible card count for all teams on a given question and seed. The individual tests vary both selection and capacity. The aggregate tests average over views. [Selection](experiments/analysis/matched/selection.py) · [Analysis](experiments/analysis/matched/analyze.py)

**Transfer.** The frozen runs use MuSiQue checkpoints on HotpotQA and 2WikiMultiHopQA. The target runs train separately on each dataset. In the original code, `hotpot` and `wiki` name the two targets. [Scoring](experiments/analysis/cross/qa/analyze.py) · [Training controls](experiments/analysis/cross/qa/qa36/compare.py)

## Single-GPU throughput

Run `python -B experiments/checks/throughput.py Software.zip --output rates.csv` to reconstruct the inference rates from individual MuSiQue records. Use a new output path. The script checks each method against the saved summary and pairs short and long generations by question and seed.

Output throughput divides all generated tokens by the total recorded wall time. Question throughput divides the number of evaluated questions by that same time. Single-agent batches amortize time over up to eight questions. A swarm runs one search at a time, including calls to multiple readers. These are rates for the recorded schedules.

The two normalized columns use the nominal GPU capacity and the configured engine budget respectively. Neither measures peak GPU memory. Per-question input tokens include repeated board reads.

## Scope of the release

The CPU checks reconstruct statistics from saved numerical summaries. They do not generate new trajectories. Some scripts retain historical table numbers and method labels. The paper combines several outputs into one table.

The exact reply-set check requires the additional private evaluation records `branches46.json` and `paired.json`. [The verification script](experiments/checks/check_replies.py) specifies their hashes and checks the bootstrap. The synthetic tests exercise the same trigger logic without private records.

Training scripts preserve the original Linux job layout and expect separate model checkpoints, authorized datasets, split manifests and GPU infrastructure. The repository excludes original questions, passages, generated responses, weights and private trajectories. Follow the [CPU entry point](reproduce.py) to reproduce results from the submission.
