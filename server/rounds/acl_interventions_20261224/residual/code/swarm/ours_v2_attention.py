"""Transformers reference decode with a single shared prefix KV per layer."""
import argparse
from contextlib import contextmanager, nullcontext
from copy import copy
from importlib import import_module
from importlib.metadata import version
from itertools import islice
import json
from time import monotonic

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, DynamicLayer

from .episodes import body
from .ours_v2 import BASES, OUT
from .policy import use_pytorch_delta_rule
from .runtime import MODELS, SEED, guarded, prompt_ids, snapshot, write_json
from .tasks import load_problems
from .width_decode import LENGTHS, WIDTHS

PRIVATE = 256
DECODE = 128


class BranchLayer(DynamicLayer):
    """Preallocate both engines' writable KV; only the stock engine copies the prefix."""

    def __init__(self, prefix, width, capacity, shared):
        super().__init__()
        self.prefix_length = int(prefix.get_seq_length())
        self.prefix_keys = prefix.keys
        self.prefix_values = prefix.values
        self.stored_prefix = self.prefix_keys.shape[-2]
        self.sliding_window = getattr(prefix, "sliding_window", None)
        self.is_sliding = prefix.is_sliding
        self.private_length = 0
        self.visible_prefix = self.stored_prefix
        self.shared = shared
        self.initial_offset = self.prefix_length - self.stored_prefix
        self.base = 0 if shared else self.stored_prefix
        size = self.base + capacity
        self.keys = prefix.keys.new_empty((width, prefix.keys.shape[1], size, prefix.keys.shape[-1]))
        self.values = prefix.values.new_empty((width, prefix.values.shape[1], size, prefix.values.shape[-1]))
        self.dtype, self.device = self.keys.dtype, self.keys.device
        if not shared:
            self.keys[..., :self.base, :].copy_(prefix.keys)
            self.values[..., :self.base, :].copy_(prefix.values)
        self.is_initialized = True

    def get_seq_length(self):
        return self.prefix_length + self.private_length

    def get_mask_sizes(self, query_length):
        length = self.get_seq_length()
        offset = max(0, length - self.sliding_window + 1) if self.is_sliding else 0
        return length + query_length - offset, offset

    def get_max_length(self):
        return self.sliding_window if self.is_sliding else -1

    def update(self, keys, values, *args, **kwargs):
        offset = self.get_mask_sizes(keys.shape[-2])[1]
        start = self.base + self.private_length
        end = start + keys.shape[-2]
        self.keys[..., start:end, :].copy_(keys)
        self.values[..., start:end, :].copy_(values)
        self.private_length += keys.shape[-2]
        self.visible_prefix = max(self.prefix_length - offset, 0)
        left = max(offset - self.prefix_length, 0) if self.shared else offset - self.initial_offset
        return self.keys[..., left:end, :], self.values[..., left:end, :]

    def prefix(self):
        start = self.stored_prefix - self.visible_prefix
        return self.prefix_keys[..., start:, :], self.prefix_values[..., start:, :]


def branch_cache(prefill_cache, width, capacity, shared):
    layers = []
    for layer in prefill_cache.layers:
        if isinstance(layer, DynamicLayer):
            branch = BranchLayer(layer, width, capacity, shared)
        else:
            # DeltaNet's small recurrent states have a separate copy for each continuation.
            branch = copy(layer)
            branch.conv_states = {i: x.repeat_interleave(width, dim=0) if x is not None else None
                                  for i, x in layer.conv_states.items()}
            branch.recurrent_states = {i: x.repeat_interleave(width, dim=0) if x is not None else None
                                       for i, x in layer.recurrent_states.items()}
            branch.has_previous_state = layer.has_previous_state.copy()
        layers.append(branch)
    return Cache(layers=layers)


def attention(query, prefix, private, mask, scaling, softcap=None):
    batch, heads, count, channels = query.shape
    key_s, value_s = prefix
    key_p, value_p = private
    kv_heads = key_p.shape[1]
    groups = heads // kv_heads
    shared_count, private_count = key_s.shape[-2], key_p.shape[-2]

    # Each KV head receives all batch queries in a single matrix product.
    packed = query.reshape(batch, kv_heads, groups * count, channels)
    shared_queries = packed.transpose(0, 1).reshape(kv_heads, batch * groups * count, channels)
    s = torch.bmm(shared_queries, key_s[0].transpose(1, 2))
    s = s.view(kv_heads, batch, groups, count, shared_count).transpose(0, 1)
    p = torch.matmul(packed, key_p.transpose(-1, -2)).view(batch, kv_heads, groups, count, private_count)
    s, p = s * scaling, p * scaling
    if softcap is not None:
        s, p = (s / softcap).tanh() * softcap, (p / softcap).tanh() * softcap
    if mask is not None:
        if mask.shape[1] == 1:
            mask = mask.unsqueeze(1)
        else:
            mask = mask.reshape(mask.shape[0], kv_heads, groups, count, shared_count + private_count)
        s, p = s + mask[..., :shared_count], p + mask[..., shared_count:]

    # Both segments use the common normalizer, computed stably in fp32.
    s, p = s.float(), p.float()
    pivot = torch.maximum(s.amax(dim=-1, keepdim=True), p.amax(dim=-1, keepdim=True))
    s, p = (s - pivot).exp(), (p - pivot).exp()
    normalizer = s.sum(dim=-1, keepdim=True) + p.sum(dim=-1, keepdim=True)
    s, p = (s / normalizer).to(query.dtype), (p / normalizer).to(query.dtype)
    shared_probs = s.transpose(0, 1).reshape(kv_heads, batch * groups * count, shared_count)
    result_s = torch.bmm(shared_probs, value_s[0]).view(kv_heads, batch, groups, count, channels).transpose(0, 1)
    result_p = torch.matmul(p.reshape(batch, kv_heads, groups * count, private_count), value_p)
    output = result_s + result_p.view(batch, kv_heads, groups, count, channels)
    return output.reshape(batch, heads, count, channels).transpose(1, 2).contiguous()


@contextmanager
def shared_attention(model, cache):
    implementation = import_module(type(model.base_model).__module__)
    if not hasattr(implementation, "eager_attention_forward"):
        implementation = import_module(type(model).__module__)
    stock = implementation.eager_attention_forward

    def dispatch(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        layer = cache.layers[module.layer_idx]
        if not layer.visible_prefix:
            return stock(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
        assert not dropout
        return attention(query, layer.prefix(), (key, value), attention_mask, scaling, kwargs.get("softcap")), None

    implementation.eager_attention_forward = dispatch
    try:
        yield
    finally:
        implementation.eager_attention_forward = stock


def inputs(tokenizer):
    material = [prompt_ids(tokenizer, body(p.policy_input(), all_evidence=True))
                for p in islice(load_problems("musique", "dev"), 64)]
    return material


def cut(material, start, length):
    tokens = []
    while len(tokens) < length:
        tokens.extend(material[start % len(material)][:length - len(tokens)])
        start += 1
    return tokens


def tensor(tokens, model):
    return torch.tensor(tokens, device=model.device)


def forward(model, ids, cache=None):
    return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)


def branched_logits(model, prefill, suffix, shared):
    cache = branch_cache(prefill, suffix.shape[0], suffix.shape[1], shared)
    if not shared:
        return forward(model, suffix, cache).logits
    with shared_attention(model, cache):
        return forward(model, suffix, cache).logits


def compare_logits(model, prefix, suffix):
    prefill = forward(model, prefix).past_key_values
    stock = branched_logits(model, prefill, suffix, False).float()
    shared = branched_logits(model, prefill, suffix, True).float()
    difference = (stock - shared).abs()
    return {"max_abs_logit": float(difference.max()), "mean_abs_logit": float(difference.mean()),
            "argmax_matches": int((stock.argmax(-1) == shared.argmax(-1)).sum()),
            "max_abs_stock_logit": float(stock.abs().max())}


def equality(model, base, dtype, material, stack):
    root = OUT / "attention" / base / "equality" / dtype
    for case in range(20):
        path = root / f"{case:02d}.json"
        if path.is_file():
            continue
        length = 2000
        prefix = tensor([cut(material, case, length)], model)
        suffix = tensor([cut(material, 20 + case + j, 32) for j in range(8)], model)
        try:
            comparison = compare_logits(model, prefix, suffix)
        except torch.OutOfMemoryError:
            if dtype != "float32":
                raise
            comparison = None
        if comparison is None:
            torch.cuda.empty_cache()
            length = 512
            comparison = compare_logits(model, prefix[:, :length], suffix)
        saved = {"base": base, "dtype": dtype, "prefix_tokens": length, "suffix_tokens": 32, "suffixes": 8,
                 "inference_stack": stack, **comparison}
        write_json(path, saved)
        print(path.relative_to(OUT), saved["max_abs_logit"], flush=True)


def decode(model, prefill, suffix, shared):
    cache = branch_cache(prefill, suffix.shape[0], suffix.shape[1] + DECODE, shared)
    with shared_attention(model, cache) if shared else nullcontext():
        first = forward(model, suffix, cache).logits.argmax(-1)
        torch.cuda.synchronize()
        started = monotonic()
        generated = []
        ids = first
        for _ in range(DECODE):
            ids = forward(model, ids, cache).logits.argmax(-1)
            generated.append(ids)
        torch.cuda.synchronize()
        seconds = monotonic() - started
    return seconds, torch.cat(generated, dim=1).tolist()


def timing(model, base, material, stack):
    root = OUT / "attention" / base / "timing"
    for length in LENGTHS:
        prefix = tensor([cut(material, 0, length)], model)
        prefill = forward(model, prefix).past_key_values
        failed = set()
        for width in WIDTHS:
            suffix = tensor([cut(material, 20 + i, PRIVATE) for i in range(width)], model)
            for repeat in range(3):
                methods = ("stock", "shared") if repeat != 1 else ("shared", "stock")
                for method in methods:
                    path = root / f"l{length}_b{width}_r{repeat}_{method}.json"
                    if path.is_file():
                        if json.loads(path.read_text()).get("failure"):
                            failed.add(method)
                        continue
                    if method in failed:
                        continue
                    torch.cuda.reset_peak_memory_stats()
                    saved = {"base": base, "dtype": "bfloat16", "width": width, "prefix_tokens": length,
                             "private_tokens": PRIVATE, "repeat": repeat, "method": method,
                             "inference_stack": stack, "generated_tokens": DECODE}
                    try:
                        seconds, generated = decode(model, prefill, suffix, method == "shared")
                    except torch.OutOfMemoryError:
                        saved["failure"] = "out of memory"
                        failed.add(method)
                    else:
                        saved.update(seconds=seconds, seconds_per_step=seconds / DECODE, outputs=generated)
                    saved["peak_gpu_bytes"] = torch.cuda.max_memory_reserved()
                    write_json(path, saved)
                    print(path.relative_to(OUT), saved.get("seconds_per_step", saved.get("failure")), flush=True)
                    if method in failed:
                        torch.cuda.empty_cache()
        del prefill


@torch.inference_mode()
def run(base, mode, dtype):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    if base.startswith("qwen") and dtype == "float32":
        use_pytorch_delta_rule()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 76_000_000_000 / total))
    weights = snapshot(base)
    started = monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        weights, device_map="cuda", dtype=getattr(torch, dtype), attn_implementation="eager", local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    stack = {"framework": "transformers", "transformers": version("transformers"), "torch": version("torch"),
             "model_revision": MODELS[base]["revision"], "dtype": dtype, "attention": "eager",
             "load_seconds": monotonic() - started}
    material = inputs(tokenizer)
    if mode == "equality":
        equality(model, base, dtype, material, stack)
    else:
        assert dtype == "bfloat16"
        timing(model, base, material, stack)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=BASES)
    parser.add_argument("mode", choices=("equality", "timing"))
    parser.add_argument("dtype", choices=("bfloat16", "float32"))
    args = parser.parse_args()
    run(args.base, args.mode, args.dtype)


if __name__ == "__main__":
    guarded(main)
