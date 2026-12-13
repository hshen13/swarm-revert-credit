# I8″ replay

The earlier I8 replay was stopped after 81 GPU-lock seconds when A37 replaced its input batch. Neither B1 pass had completed, leaving its table empty.

qwen35_9b, 3072 reader outputs across 128 rollouts of 128 tasks. Transformers 5.17.0, torch.bfloat16. Model load took 12.6 seconds.

Both replay paths use within-rollout centered machine check on used outputs.

| Replay | Loss | Forward tokens | Seconds | Peak allocated GB |
| --- | ---: | ---: | ---: | ---: |
| padded | -842.347968 | 1298072 | 632.7 | 20.94 |

The B1 prefix-tree pass exited 1 after 0 completed tasks. The fused recurrent delta-rule kernel does not implement backward. The registered Stage C fallback is padded replay.

## Gradient variance

B2 saved 128 sampled rollouts from 32 tasks. Padded replay reached 32 task gradient summaries in memory and timed out before writing the variance result. A, V, V/A, and G* are unavailable.

## Output-only LoRA

Installed vLLM 0.30.0+cu129 does not support output-only activation. LoRA is set on the request and applied to all of its scheduled input tokens, including prefill.

Completed I8″ GPU lock time 3502 seconds.
Total including the superseded I8 hold was 3583 of the 3,600-second Stage B cap.
