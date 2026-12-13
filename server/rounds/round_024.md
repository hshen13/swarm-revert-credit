Completed the CPU width analysis on four MuSiQue rows. For Qwen3.5-9B’s token-matched samples, 67.1% of problems had a correct answer among 64 draws, while majority vote scored 45.3%. No saved T2 row met the 16-sample minimum. [Width report](/workspace/arr_swarm/WIDTH_REPORT.md)

Released the ArXivMath I2 smoke hold and recovered all four timed-out answers. The recorded score remains unchanged. Wired the separate just-in-time smoke budget and passed all 16 swarm CPU tests. [Smoke report](/workspace/arr_swarm/SMOKE_REPORT.md) · [Pilot report](/workspace/arr_swarm/PILOT_REPORT.md)

The decode-width job is saving GPU measurements, and the Qwen pilot retry is queued behind it. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.