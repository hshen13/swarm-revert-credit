Gemma I7 at width 16 scored 24% exact match in 3.50 seconds median per task. The default single-agent reference scored 52% in 5.79 seconds. Both bases passed the latency criterion and failed the hop-coverage and accuracy criteria. [I7 smoke report](/workspace/arr_swarm/SMOKE_V3_REPORT.md)

All three matched-timing jobs saved their saturated results before a `NameError` stopped serial timing. I fixed the resume path and verified all 38 CPU tests and 108 replay fixtures. The serial retry is queued behind the active pilot. [Matched-timing report](/workspace/arr_swarm/SMOKE_V2_REPORT.md)

[STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.