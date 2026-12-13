**Amendment 02 to stages 0 and 1 (registered before any stage-1 output exists).** It follows the main line's duplication check of 2026-11-26 (`lit/K_dup_check_swarm_rl_rubric.md`, now in `lit/`). Four changes.

**1. True contribution c is measured by substitution.** C3 (arXiv 2603.06859, Proposition 1) shows that removing a message which later agents read changes what they observe, so removal measures the value of the agent's presence, with an offset that more rollouts do not shrink; substituting a resample from the same context gives the per-decision advantage. Therefore:
- c_sub (primary; the rubric information of P-3 and the calibration g use this): keep branch = the board with the post, continued K times; substitute branch = K fresh posts sampled from the same prompt as the post with distinct seeds, each put in the post's place and continued once. c_sub = mean success of the keep branch minus mean success of the substitute branch.
- c_rem (secondary, reported next to it): the removal difference as written in CODEX_GOAL section 3, on the same posts, K continuations.
- P-3 reports the information table for both, and the agreement between c_sub and c_rem (Spearman, sign agreement). Selection uses c_sub.

**2. The comparison group must share the prompt exactly.** GRPO grouping across prompts that differ by role is known to fail (AT-GRPO, arXiv 2510.11062; Dr. MAS, arXiv 2602.08847).
- Default of OURS: agents have no role suffix. Where every agent has the same information (T2, T4, and T1 from round 2 on under evidence placement (b)), the N posts of a round are N samples from one prompt and form the group.
- General rule in code: a group is the set of posts whose prompts are token-identical. T1 round 1 (each agent has its own evidence) groups the same agent slot across the G episodes of the problem, whose round-1 prompts are identical. A post whose group has fewer than 2 members takes its baseline from a running mean and standard deviation per (round, agent slot). Log group sizes.
- Roles become an ablation of stage 3: role suffixes on, with advantages normalised per role. Built and smoked now.

**3. Baselines added.**
- R7 LEAD-RL-style (arXiv 2611.17041): structure I3, shared policy, final correctness as the only team reward, a training-time rubric that labels each subagent report helpful, neutral or harmful and gates its inherited team advantage; the judge may see the reference answer, as in that paper. Read the paper for the gate; if official code exists, check against it.
- R8 C3-style credit: structure I5, the advantage of every post is its c_sub (K continuations), no rubric and no judge. It is the reference for credit quality and for cost.
- R2 is also the rule of Avalon-M1 (arXiv 2611.32539): one team advantage for every token of a shared policy. Name both in tables.
- R7 and R8 join S-D and P-5. Stage 3 adds one ablation of OURS: the calibration map replaced by a doubly-robust correction of the rubric prediction with inverse selection probabilities, as PCCC-RL (arXiv 2606.05263).

**4. Noise floor of the fork path.** Re-feeding a prefix is not the same as resuming the live KV state unless kernels are batch-invariant (arXiv 2606.15621).
- S-C adds an A/A check: for 32 posts, run the keep branch twice with the same seeds, and once more with different seeds. Report how often the same-seed repeats give different final answers and the spread of an A/A "credit" (keep minus keep). This is the noise floor every credit number is read against.
- Record in every credit run whether vLLM's batch-invariant kernels are on. If they are available for a base without changing its speed class, use them on the fork path and say so; if not, report the A/A numbers.

**Sizes.** Smoke cap stays 10 GPU-h. Stage 1 cap 40 GPU-h (was 36): P-3 measures two credit definitions on the same posts (the keep branch is shared).
