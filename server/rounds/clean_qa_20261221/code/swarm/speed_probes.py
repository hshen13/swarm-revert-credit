"""Prefix fan-out and hardware constants measured inside the GPU lock."""
from dataclasses import replace
from statistics import median

from .engine import Request
from .episodes import body
from .runtime import SEED, write_json
from .tasks import stable_seed


def prefix_at_1k(engine, problem):
    text = body(problem.policy_input(), all_evidence=True)
    ids = engine.tokenizer.encode(text, add_special_tokens=False)
    return (ids * (1024 // len(ids) + 1))[:1024]


def fanout(engine, problem, count):
    prefix = prefix_at_1k(engine, problem)
    suffixes = [engine.tokenizer.encode(f"\nResponse {seat + 1}:", add_special_tokens=False)
                for seat in range(count)]
    repeats = {mode: [] for mode in ("cold", "primed")}
    for repeat in range(3):
        requests = [Request(problem.id, "fanout", f"fanout:{seat}", "",
                            stable_seed(SEED, "fanout", count, repeat, seat), 32,
                            input_ids=prefix + suffix, min_tokens=32)
                    for seat, suffix in enumerate(suffixes)]
        for mode in (repeats if repeat % 2 == 0 else reversed(repeats)):
            assert engine.reset_cache()
            warm = []
            if mode == "primed":
                first = replace(requests[0], seed=stable_seed(requests[0].seed, "warm"), action="fanout:warm",
                                cap=1, min_tokens=0, input_ids=prefix)
                warm = engine.generate([first], temperature=0.0)
            rows = engine.generate(requests, temperature=0.0)
            calls = warm + rows
            repeats[mode].append({
                "wall_seconds": max(row["end"] for row in calls) - min(row["start"] for row in calls),
                "cached_prompt_tokens_per_request": [row["cached_prompt_tokens"] for row in rows],
                "calls": calls,
            })
    medians = {mode: median(row["wall_seconds"] for row in rows) for mode, rows in repeats.items()}
    return {"agents": count, "prefix_tokens": len(prefix), "median_wall_seconds": medians, "repeats": repeats,
            "selected": min(medians, key=medians.__getitem__)}


def single_stream(engine, problem):
    rows = []
    prefix = prefix_at_1k(engine, problem)
    for repeat in range(3):
        assert engine.reset_cache()
        request = Request(problem.id, "decode-probe", f"decode-probe:{repeat}", "",
                          stable_seed(SEED, "decode-probe", repeat), 128, input_ids=prefix, min_tokens=128)
        row, = engine.generate([request], temperature=0.0)
        rows.append(row)
    rates = [(row["completion_tokens"] - 1) / row["decode_seconds"] for row in rows]
    return {"prompt_tokens": len(prefix), "median_tokens_per_second": median(rates),
            "tokens_per_second": rates, "calls": rows}


def card_constants(path):
    import torch

    if path.is_file():
        return

    def seconds(operation, iterations):
        operation()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            operation()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / 1000

    with torch.no_grad():
        count, copies = 2**28, 16
        source = torch.ones(count, device="cuda", dtype=torch.bfloat16)
        destination = torch.empty_like(source)
        bandwidth = [2 * count * source.element_size() * copies / seconds(lambda: destination.copy_(source), copies)
                     for _ in range(3)]
        del source, destination
        size, products = 8192, 8
        left = torch.ones((size, size), device="cuda", dtype=torch.bfloat16)
        right = torch.ones_like(left)
        result = torch.empty_like(left)
        throughput = [2 * size**3 * products / seconds(lambda: torch.mm(left, right, out=result), products)
                      for _ in range(3)]
    write_json(path, {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "dtype": "bfloat16",
                      "memory_bandwidth_bytes_per_second": bandwidth, "median_B": median(bandwidth),
                      "matmul_flops_per_second": throughput, "median_F": median(throughput),
                      "copy_elements": count, "copy_iterations": copies,
                      "matmul_side": size, "matmul_iterations": products})


MODEL_PROBE_WORKER = "swarm.speed_probes.ModelProbeWorker"


class ModelProbeWorker:
    def swarm_model_constants(self):
        from vllm.v1.kv_cache_interface import AttentionSpec

        parameters = list(self.get_model().parameters())
        layers = [{"name": name, "bytes_per_token": spec.real_page_size_bytes / spec.block_size,
                   "sliding_window": getattr(spec, "sliding_window", None)}
                  for name, spec in self.get_kv_cache_spec().items() if isinstance(spec, AttentionSpec)]
        return {"parameters": sum(p.numel() for p in parameters),
                "weight_bytes": sum(p.numel() * p.element_size() for p in parameters),
                "kv_layers": layers, "kv_bytes_per_token": sum(row["bytes_per_token"] for row in layers)}


def model_constants(engine):
    [result] = engine.llm.collective_rpc("swarm_model_constants")
    if engine.key == "gemma4_26b":
        result.update(nominal_active_parameters=4_000_000_000, nominal_active_weight_bytes=8_000_000_000)
    return result
