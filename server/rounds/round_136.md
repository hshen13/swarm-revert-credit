Amendment 22 is complete. After 64 optimizer steps per arm, S scored **25/50 exact match** on the development set versus **17/50** for BL-MAGRPO-8, a paired gain of **16 percentage points** (95% CI +2 to +30). Relay fill was 24.0% versus 5.6%. S met all seven registered predictions, including the shared relay-fill comparison. BL-MAGRPO-8 met two of six. [Training report](/workspace/arr_swarm/TRAIN_A13_REPORT.md:715)

BL-MAGRPO-8 ran between S’s failed CUDA hold and its successful retry. The retry resumed from the saved checkpoint and rollouts. The rejected fallback supplied no training scores. Both reports reproduced from the saved manifest, and 21 focused CPU tests passed.

No eligible GPU work remains. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.