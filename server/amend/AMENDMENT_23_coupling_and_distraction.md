# Amendment 23 — two measurements that test the revised laws (coupling, distraction)

Applies to qwen35_9b stage D. These are measurements only; there are no new training arms. Predictions are written before any run. The Amendment 21 and 22 holds stay.

## 1. Why

**Amendment 22 outcome.**
- S met all seven registered predictions at update 8: EM 25/50, the registered point; relay fill 0.24; exact share 0.45.
- BL-MAGRPO-8 met two of six.

**Three new facts in the saved data.**

1. **Coupling.** One adapter is shared by every reader.
   - In S, NONE outputs and unposted (duplicate-blocked) outputs receive exactly zero removal credit. The cards of wave-1 readers holding no gold hop received net credit between −3.4 and +2.4 per update, with mixed sign.
   - Yet the wave-1 non-holder NONE rate on the development set went 0.375 (D0′) → 0.006 (S u4) → 0.000 (S u8).
   - Woken non-holders echoing the trigger rose from 0.25 to 0.49–0.53 of their outputs.
   - Over the same updates, holders writing the exact hop received positive credit in 8 of 8 updates, summing to +0.1 to +22 per update.
   - So uncredited decisions moved with the credited decision they share parameters with.
2. **Sign stability.**
   - Under S, each causally relevant class kept one credit sign in every update: holder exact 8/8, later-hop exact 8/8, relay exact 7/7.
   - Under BL-MAGRPO-8, the same classes changed sign between updates: holder exact was positive in 5/8. Their net-to-gross credit ratio was 0.14–0.33.
   - This is why one-batch responses extrapolated for S (all seven predictions passed) but not for MAGRPO-8.
3. **Distraction.**
   - Across 12 development readouts, q_L falls with the number of non-hop cards k: σ(2.228 − 0.193 k).
   - But S u8 kept about 9.6 cards per task while q_L rose from 0.68 (u4) to 0.81 (u8). The answerer is trained too, so the cross-sectional law confounds board content with answerer quality.

K tests coupling causally. D tests distraction causally at a fixed answerer.

## 2. K — coupling, on the fixed A21 B batch

- **Setup.** Same batch (BL-MAGRPO update-1 batch, 64 rollouts) as A21 B, with the same loss, optimizer, 8-step schedule and probes P1–P4. Start from the base model each time.
- **Credit.** E5 credit (removal credit scored with s_sync), restricted two ways:
  - **K1 (holders only):** E5 credit on outputs of readers whose share holds a gold hop; 0 on all other outputs.
  - **K2 (non-holders only):** E5 credit on outputs of readers whose share holds no gold hop; 0 on holder outputs.
- **Labels.** Gold hops only label holders in this measurement. They never enter a training run that is evaluated as a method.
- **Readout.** The P1–P4 contrasts, as in A21 B.

**Predictions** (full E5 at S = 8 gave P1 +1.958, P2 +0.974):

| Id | Quantity | Prediction |
|---|---|---|
| K-a | K1 P2 (non-holder VALUE − NONE) | ≥ 0.58 (≥ 60% of full E5), although K1 gives non-holders zero credit |
| K-b | K1 P1 (holder VALUE − NONE) | 1.56–2.36 (within ±0.4 of full E5) |
| K-c | K2 P1 and K2 P2 | both \|Δ\| ≤ 0.35 |

## 3. D — distraction at a fixed answerer, on saved development boards

**Boards.** Take every development item where the last gold hop is on the final board:

| Readout | Items with the last hop on the board |
|---|---|
| D0′ (a′) | 11 |
| S u4 | 25 |
| S u8 | 31 |
| BL-MAGRPO-8 u8 | 16 |

**Rebuilds.** Rebuild the final answerer prompt three ways, with the same prompt builder and that readout's adapter:
- (i) the full final board;
- (ii) the board minus every card that is not a gold-hop fact;
- (iii) the board minus a seeded random half (rounded down) of those cards.

**Readouts, per rebuild:**
- the answerer sampled 8 times with the evaluation decoding settings and seeds 0–7; report the mean EM per board;
- teacher-forced s_sync.

**Predictions:**

| Id | Quantity | Prediction |
|---|---|---|
| D-a | Mean sampled EM, (ii) − (i), pooled over all 83 boards | ≥ +0.04 |
| D-b | The same on S u4 boards | ≥ +0.08 |
| D-c | (ii) − (i) on S u8 boards vs on S u4 boards | S u8 smaller (the answerer trained further resists distraction) |
| D-d | (iii) | between (i) and (ii) on the pooled mean |
| D-e | Teacher-forced s_sync per removed card, pooled | positive, and no more than half the sampled-EM effect per removed card |

D-e tests why removal credit gives non-holder cards almost nothing: the average is between −0.008 and +0.007 per card in S updates 3, 5 and 6.

## 4. Order, cost, report

- **Order.** K1, K2, then D.
- **Caps.** 1,800 GPU-lock seconds for K and 1,800 for D.
- **Report.** Add "Amendment 23" to `TRAIN_A13_REPORT.md`:
  - the K table: the full E5 row copied from A21 B, plus K1 and K2;
  - the D table: per readout and pooled, for (i), (ii) and (iii), with sampled EM and s_sync;
  - each prediction marked passed or failed.
- **CPU tests.**
  - The K1 and K2 masks partition E5's nonzero credits exactly.
  - The D rebuilds keep card order and remove only the listed cards.

## 5. Unchanged

Hard rules. Gold hops are used only to label outputs and cards for measurement, and never enter training that is evaluated as a method. The A62 and A49 holds remain.
