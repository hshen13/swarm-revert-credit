"""Run the full checkpoint and training adapter on CPU before taking a GPU ticket."""
import argparse
import importlib.metadata
import time

from .policy import completion_logprobs, load_policy
from .runtime import MODEL_CATALOG, ROOT, guarded, prompt_ids, snapshot, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_CATALOG)
    args = parser.parse_args()
    import torch
    from transformers import AutoTokenizer

    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(20261126)
    model_path = snapshot(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    question = "What is 2 + 2? Give only the answer."
    disabled = prompt_ids(tokenizer, question)
    enabled = prompt_ids(tokenizer, question, thinking=True)
    assert disabled and enabled and disabled != enabled
    messages = [{"role": "user", "content": question}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if args.model.startswith("qwen"):
        assert "<think>\n\n</think>" in rendered
    else:
        assert "<|think|>" not in rendered
    print(f"Loading {model_path} in BF16 on CPU", flush=True)
    policy = load_policy(args.model, "cpu").train()
    completion = tokenizer.encode("4", add_special_tokens=False)
    # The full template was exercised above. Keep the CPU sequence short on
    # hosts lacking native BF16 matmul, while exercising every checkpoint layer.
    prompt = disabled[-2:]
    loss = -completion_logprobs(policy, prompt, completion).mean()
    loss.backward()
    grads = [p.grad for p in policy.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all().item() for g in grads)
    assert any(torch.count_nonzero(g).item() for g in grads)
    result = {
        "model": MODEL_CATALOG[args.model], "device": "cpu", "dtype": "bfloat16",
        "prompt_tokens_off": len(disabled), "prompt_tokens_on": len(enabled),
        "forward_tokens": len(prompt) + len(completion),
        "lora_rank": 16, "lora_alpha": 32, "loss": loss.item(),
        "gradient_tensors": len(grads),
        "trainable_parameters": sum(p.numel() for p in policy.parameters() if p.requires_grad),
        "seconds": time.monotonic() - start,
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "transformers", "peft", "accelerate", "flash-linear-attention")},
    }
    write_json(ROOT / "results/preflight" / f"{args.model}.json", result)
    print(result)


if __name__ == "__main__":
    guarded(main)
