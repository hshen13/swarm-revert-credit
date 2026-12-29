"""Hugging Face policy loading and token-level log probabilities."""
from .runtime import MODEL_CATALOG, snapshot

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def use_pytorch_delta_rule():
    import inspect

    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        if hasattr(modeling, name):
            setattr(modeling, name, inspect.unwrap(getattr(modeling, name)))


def load_policy(key, device, dtype=None):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM

    if device == "cpu" and key.startswith("qwen"):
        # FLA is a CUDA implementation. Use the Transformers CPU reference.
        use_pytorch_delta_rule()

    path = snapshot(key)
    options = {}
    if key == "qwen38":
        from transformers import Qwen3_5Config

        # vLLM registers a different composite config under the same model type.
        # Transformers needs its own config class to select the text subconfig.
        options["config"] = Qwen3_5Config.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype or torch.bfloat16,
        attn_implementation=MODEL_CATALOG[key]["training_attention"], local_files_only=True,
        **options,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
        target_modules=list(TARGET_MODULES), task_type=TaskType.CAUSAL_LM,
        # Gemma's multimodal towers reuse projection names for different modules.
        exclude_modules=r"^(?!model\.language_model\.).*" if key in ("gemma4_26b", "gemma4_31b") else None,
    )
    return get_peft_model(model, adapter)


def completion_logprobs(model, prompt, completion, temperature=1.0):
    import torch

    if not prompt or not completion:
        raise ValueError("A training action requires prompt and completion tokens")
    ids = torch.tensor([tuple(prompt) + tuple(completion)], device=model.device)
    # The first completion token is predicted at the last prompt position.
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(completion) + 1).logits
    labels = ids[:, len(prompt):]
    values = logits[:, :-1].float() / temperature
    return values.log_softmax(dim=-1).gather(-1, labels.unsqueeze(-1))[0, :, 0]
