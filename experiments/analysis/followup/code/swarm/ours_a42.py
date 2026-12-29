from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

def qwen_serving_adapter(checkpoint):
    """Export the text-only PEFT weights for vLLM's conditional model."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    target = checkpoint / "vllm"
    if (target / "adapter_model.safetensors").is_file():
        return target
    weights = checkpoint / "adapter_model.safetensors"
    prefix = "base_model.model.model.layers."
    serving_prefix = "base_model.model.model.language_model.layers."
    tensors = load_file(weights)
    if not tensors or any(not name.startswith(prefix) for name in tensors):
        raise ValueError(f"Unexpected Qwen PEFT tensor names in {weights}")
    with safe_open(weights, framework="pt") as handle:
        metadata = handle.metadata()
    with TemporaryDirectory(dir=checkpoint) as temporary:
        staging = Path(temporary) / "vllm"
        staging.mkdir()
        copyfile(checkpoint / "adapter_config.json", staging / "adapter_config.json")
        save_file({serving_prefix + name.removeprefix(prefix): tensor
                   for name, tensor in tensors.items()},
                  staging / "adapter_model.safetensors", metadata=metadata)
        staging.rename(target)
    return target
