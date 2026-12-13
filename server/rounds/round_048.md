Completed the A28 replay. The T1 discrepancy remains unresolved. Correcting forced closing-token handling reduced the four T2/T4 maximum log-probability differences to 0.67–2.37. T5 closed after one saved Qwen repeat covering 30 queries per arm. [Smoke v2 report](/workspace/arr_swarm/SMOKE_V2_REPORT.md)

Qwen I7 scored 4/50, 0/50, and 7/50 exact matches at widths 2, 4, and 8. The headline width and paired references are pending. Gemma’s staged no-thinking reference uses its provisional 2,048-token cap. [Smoke v3 report](/workspace/arr_swarm/SMOKE_V3_REPORT.md)

The detached chain continues through Gemma I7, matched timing, and pilot part 11. All 16 swarm CPU tests passed. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.