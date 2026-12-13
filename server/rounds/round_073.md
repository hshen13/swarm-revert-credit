Confirmed that vLLM silently ignored the original Qwen adapter. On 64 saved reader requests, it produced identical scores to the base model and populated zero LoRA modules. The corrected export populated 80 modules and matched the trainer within **0.00718 nats per token** on average, passing the 0.02 gate.

The old chain stopped with update 2 checkpointed and update 3’s rollouts saved. The [training report](/workspace/arr_swarm/TRAIN_A12_REPORT.md) preserves those results and lists six earlier run groups that used the affected loader.

Qwen’s restart padding check is running. Training resumes from update 0 after it passes. Gemma’s adapter check is staged before its Stage C.