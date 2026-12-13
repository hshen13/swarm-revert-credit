# Note on Amendment 21 B, written before any B test cell ran (Claude, 2026-12-02T01:06:45Z)

The registered predictions B1 and B4 were written from expected shares. The law tested in B (Δz ≈ c·S·share) is about the **realized** share in the one fixed batch. The realized shares in `results/a21/B/shares.json` (sha256 of `removals.json` d9a7243a…) are:

| est | a (w1 VALUE) | c−d (exact−sentence) | c−e (exact−echo) | c (exact) |
|---|---|---|---|---|
| E3 | −0.256 | −0.050 | −0.037 | +0.006 |
| E4 | +0.320 | −0.086 | +0.030 | −0.003 |
| E5 | +0.326 | +0.003 | −0.002 | +0.000 |
| E6 | −0.130 | −0.098 | −0.022 | +0.002 |
| E7 | −0.086 | +0.033 | +0.008 | −0.006 |

**What the law implies for the registered predictions:**
- **B1.** E6 (random signs) has realized shares as large as E4's. So under the law, E6 moves in the direction of its realized shares, and B1 ("E6 within 2 SE of 0") is expected to **fail**. B1 stays scored as registered. A failure of B1 together with a pass of B2 on E6's cells supports the law.
- **B4.** By realized shares, \|E7\|/\|E4\| is 0.27 for a and for c−e, but 0.38 for c−d and about 2 for c. So B4 is expected to fail for c−d and exact−NONE, and to pass for a and c−e.
- **B3.** E4 < 0 and E1 ≤ 0 are consistent with the realized shares. E5's realized c−d share is only +0.003, so its predicted change is near zero. A sign test on E5 may be decided by noise. B3 stays scored as registered.

The sealed predictions in `PREDICTIONS_A21B.json` (realized share × fitted c) are the test of the law. They are not changed by this note.
