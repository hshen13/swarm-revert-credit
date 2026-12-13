
## A64: Amendment 22, sync removal credit vs MAGRPO at equal optimizer steps (2026-12-02T02:00:30Z)

1. Amendment 22 is registered as `amend/AMENDMENT_22_sync_removal_credit_training.md` (sha256 83f0a302566f5903aa765fc0049b516490ef6ee666119ae2c336e02355a2df13). It adds arm S and arm BL-MAGRPO-8. Its predictions T1–T7 are in §3 and were written before any run.
2. **Order.** Write and pass its CPU tests first. Then run S, then BL-MAGRPO-8. Each arm is capped at 4 GPU-hours. Do not stop a running job.
3. **Reuse.**
   - For scoring and cones, reuse the A21 B code paths: s_sync, the I8⁗ final-prompt rebuild, and the cone with shared children kept.
   - For the woken-holder classes, reuse the A21 relay-situation definition.
4. **Holds.** The Amendment 21 holds stay in force: BL-SHARP, BL-CCPO, BL-COSAC, BL-MaxRL, BL-1GRPO, BL-MAPPO and BL-DrMAS-r2 remain held.
