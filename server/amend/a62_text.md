
## A62: Amendment 21 (tests of the swarm-RL laws); remaining Amendment 19 arms held (2026-12-02T00:32:38Z)

1. **Pause.** On 2026-12-01 at 21:25Z the user paused the stage-D queue. The pause stopped BL-SHARP about 20 minutes into its first link. It also stopped the six staged dispatchers: BL-CCPO, BL-COSAC, BL-MaxRL, BL-1GRPO, BL-MAPPO and BL-DrMAS-r2. Their partial outputs are not used.
2. **Amendment 21.** It is registered as `amend/AMENDMENT_21_tests_of_swarm_rl_laws.md` (sha256 3ee2904ee2c746f1e8b78a3545472707e3a04840fdf56ed03c4e98c232377572). It holds BL-SHARP, BL-CCPO, BL-COSAC, BL-MaxRL, BL-1GRPO, BL-MAPPO and BL-DrMAS-r2. Do not relaunch them.
   - **Reason for the hold.** Optimizer steps per update were 1 for the Amendment 19 arms and arm L, and 8 for arms O–F.
   - **Later reruns.** A later amendment will rerun the baselines at 8 steps per update, after their predicted results are written.
3. **Run order.** Run Amendment 21 in the order A → B → C after its CPU tests.
   - Follow the sealing order in §4.7: fit cells first, then write and hash `results/a21/PREDICTIONS_A21B.json`, then the test cells.
   - The derivation is `DERIVATION_v17.md`, with `DERIVATION_v16.md` for removal credit.
   - The relay-situation definition for probe P3 is in `amend/claude_relay_kind4.py`.
4. **Report labels.** In `BASELINES_REPORT.md`, add a column with each arm's optimizer steps per update and in total. Label the completed Amendment 19 rows and arm L "1 optimizer step per update (8 in total)".
