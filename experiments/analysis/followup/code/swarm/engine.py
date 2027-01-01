"""Native batched vLLM generation with exact model inputs and request accounting."""
from collections import defaultdict
from dataclasses import dataclass, replace
from importlib.metadata import version
import json
from os.path import commonprefix
from time import monotonic, time

from .ordered_batch_v2 import submit
from .runtime import MODEL_CATALOG, SEED, prompt_ids, snapshot
from .tasks import stable_seed


@dataclass(frozen=True)
class Request:
    problem: str
    episode: str
    action: str
    text: str
    seed: int
    cap: int
    thinking: bool = False
    adapter: bool = True
    system: str | None = None
    temperature: float | None = None
    input_ids: list[int] | None = None
    min_tokens: int = 0
    prompt_score_tokens: int = 0
    prompt_score_tokenwise: bool = False
    stop_text: str | tuple[str, ...] | None = None
    logprobs: int | None = None
    logprob_token_ids: tuple[int, ...] = ()
    card_token_limit: int | None = None
    force_first_token: int | None = None
    thinking_token_limit: int | None = None
    visible_token_limit: int | None = None


class Engine:
    def __init__(self, key, prefix_cache, max_context=8192, adapter_path=None, memory=0.92,
                 worker_extension_cls="", max_num_seqs=None, record_token_timing=False,
                 text_stops=False, speculative_config=None, logprobs_mode=None, logits_processors=None,
                 block_size=None, enable_lora=False, async_scheduling=None, enforce_eager=False):
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm import envs as vllm_env

        started = monotonic()
        model = MODEL_CATALOG[key]
        self.key = key
        weights = snapshot(key)
        self.tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        config_path = weights / "generation_config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        eos = config.get("eos_token_id")
        if eos is None:
            config = json.loads((weights / "config.json").read_text())
            eos = config.get("text_config", {}).get("eos_token_id", config.get("eos_token_id"))
        stop_ids = eos if isinstance(eos, list) else [eos]
        self.stops = list(dict.fromkeys(x for x in [*stop_ids, self.tokenizer.eos_token_id] if x is not None))
        options = dict(
            dtype="bfloat16", enable_prefix_caching=prefix_cache, max_model_len=max_context,
            max_num_seqs=max_num_seqs or model["max_num_seqs"], max_num_batched_tokens=16384,
            gpu_memory_utilization=memory, generation_config="vllm", seed=SEED,
            trust_remote_code=False, disable_log_stats=False, skip_tokenizer_init=not text_stops,
            language_model_only=True, enable_lora=enable_lora or adapter_path is not None, max_lora_rank=16,
        )
        if speculative_config is not None:
            options["speculative_config"] = speculative_config
        if logprobs_mode is not None:
            options["logprobs_mode"] = logprobs_mode
        if logits_processors is not None:
            options["logits_processors"] = logits_processors
        if block_size is not None:
            options["block_size"] = block_size
        if async_scheduling is not None:
            options["async_scheduling"] = async_scheduling
        if enforce_eager:
            options["enforce_eager"] = True
        from pathlib import Path
        import hashlib, os, torch
        device = torch.cuda.get_device_name(0).replace(" ", "_").replace("-", "_")
        profile = Path(os.environ["VLLM_TUNED_CONFIG_FOLDER"]) / f"{device}_SHRINK.json"
        profile_sha = hashlib.sha256(profile.read_bytes()).hexdigest()
        barrier_sha = hashlib.sha256(Path(__file__).with_name("ordered_batch_v2.py").read_bytes()).hexdigest()
        if (profile_sha != "ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218" or
                barrier_sha != "1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876" or
                version("vllm") != "0.30.0+cu129" or vllm_env.VLLM_BATCH_INVARIANT or
                not vllm_env.VLLM_ENABLE_V1_MULTIPROCESSING or async_scheduling is not False or
                os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "0" or
                sorted(profile.parent.iterdir()) != [profile]):
            raise RuntimeError("Unverified offline inference settings")
        self.stack = {
            "shrink_sha256": profile_sha, "batch_submission_sha256": barrier_sha,
            "shrink_split_k": 1, "submission": "pause_enqueue_resume",
            "framework": "vllm", **{p: version(p) for p in ("vllm", "torch", "transformers")},
            "model_revision": model["revision"], "tokenizer_revision": model["revision"],
            "stop_token_ids": self.stops, "batch_invariant": vllm_env.VLLM_BATCH_INVARIANT, **options,
        }
        self.max_context = max_context
        self.record_token_timing = record_token_timing
        self.lora = None
        if adapter_path is not None:
            from vllm.lora.request import LoRARequest

            self.lora = LoRARequest("swarm", 1, str(adapter_path))
        self.llm = LLM(model=str(weights), worker_extension_cls=worker_extension_cls, **options)
        if logprobs_mode is not None or block_size is not None:
            self.stack["cache_block_size"] = self.llm.llm_engine.vllm_config.cache_config.block_size
        self.prime_shared_prefixes = False
        self.prefix_warmups = []
        self.load_seconds = monotonic() - started

    def close(self):
        self.llm.llm_engine.engine_core.shutdown(timeout=10)

    def reset_cache(self):
        return self.llm.reset_prefix_cache()

    def generate(self, requests, sequential=False, temperature=0.7):
        if sequential:
            return [self._batch([request], temperature)[0] for request in requests]
        if self.prime_shared_prefixes and len(requests) > 1:
            requests = [replace(request, input_ids=self.input_ids(request)) for request in requests]
            groups = defaultdict(list)
            for request in requests:
                groups[request.problem, request.adapter].append(request)
            warmups = []
            block_size = self.llm.llm_engine.vllm_config.cache_config.block_size
            for group in groups.values():
                if len(group) < 2:
                    continue
                prefix = commonprefix([request.input_ids for request in group])
                if len(prefix) >= block_size:
                    first = group[0]
                    warmups.append(replace(first, action=f"prefix:{first.action}", cap=1, min_tokens=0,
                                           seed=stable_seed(first.seed, "prefix"), input_ids=prefix,
                                           prompt_score_tokens=0, stop_text=None, logprobs=None,
                                           logprob_token_ids=(), card_token_limit=None, force_first_token=None,
                                           thinking_token_limit=None, visible_token_limit=None))
            self.prefix_warmups.extend(self._batch(warmups, 0.0))
        return self._batch(requests, temperature)

    def input_ids(self, request):
        if request.input_ids is not None:
            return request.input_ids
        return prompt_ids(self.tokenizer, request.text, request.thinking,
                          **({"system": request.system} if request.system is not None else {}))

    def _batch(self, requests, temperature):
        from vllm import SamplingParams

        if not requests:
            return []
        inputs = [self.input_ids(request) for request in requests]
        for request, ids in zip(requests, inputs, strict=True):
            if len(ids) + request.cap > self.max_context:
                raise ValueError(f"{request.problem}/{request.action}: {len(ids)} + {request.cap} > {self.max_context}")
        temperatures = [r.temperature if r.temperature is not None else temperature for r in requests]
        sampling = [
            SamplingParams(temperature=temp, max_tokens=r.cap, min_tokens=r.min_tokens, seed=r.seed,
                           stop_token_ids=self.stops,
                           stop=list(r.stop_text) if isinstance(r.stop_text, tuple) else r.stop_text,
                           detokenize=r.stop_text is not None,
                           skip_special_tokens=False, include_stop_str_in_output=r.stop_text is not None,
                           logprobs=r.logprobs, logprob_token_ids=list(r.logprob_token_ids) or None,
                           extra_args={"swarm_force_first_token": r.force_first_token}
                           if r.force_first_token is not None else
                           {"swarm_card_token_limit": r.card_token_limit} if r.card_token_limit else
                           {"swarm_thinking_token_limit": r.thinking_token_limit,
                            "swarm_visible_token_limit": r.visible_token_limit}
                           if r.thinking_token_limit is not None else None,
                           prompt_logprobs=0 if r.prompt_score_tokens else None)
            for r, temp in zip(requests, temperatures, strict=True)
        ]
        lora = [self.lora if request.adapter else None for request in requests] if self.lora else None
        start = monotonic()
        wall_start = time()
        outputs = submit(self.llm,
            [{"prompt_token_ids": ids} for ids in inputs], sampling, lora_request=lora, use_tqdm=False,
        )
        end = monotonic()
        rows = []
        for request, ids, output, temp in zip(requests, inputs, outputs, temperatures, strict=True):
            sample, = output.outputs
            metrics = output.metrics
            arrival = start + metrics.arrival_time - wall_start if metrics else start
            finished = metrics.last_token_ts if metrics and metrics.last_token_ts else end
            duration = max(0.0, finished - arrival)
            completion = list(sample.token_ids)
            visible = completion[:-1] if completion and completion[-1] in self.stops else completion
            rows.append({
                "problem": request.problem, "episode": request.episode, "action": request.action,
                "seed": request.seed, "cap": request.cap, "thinking": request.thinking,
                "adapter": bool(self.lora and request.adapter), "temperature": temp,
                "prompt_ids": ids, "completion_ids": completion, "prompt_tokens": len(ids),
                "cached_prompt_tokens": output.num_cached_tokens or 0, "completion_tokens": len(completion),
                "text": sample.text if request.stop_text else self.tokenizer.decode(visible, skip_special_tokens=False),
                "finish": sample.finish_reason, "wall_seconds": duration, "gpu_seconds": duration,
                "decode_seconds": metrics.last_token_ts - metrics.first_token_ts if metrics else None,
                "batch_wall_seconds": end - start, "start": start, "end": end,
                "inference_stack": self.stack,
            })
            if self.record_token_timing and metrics:
                rows[-1].update(first_token_time=metrics.first_token_ts, last_token_time=metrics.last_token_ts,
                                sequence_start=arrival, sequence_end=finished, preemptions=metrics.num_preemptions)
            if request.prompt_score_tokens:
                count = request.prompt_score_tokens
                token_scores = output.prompt_logprobs[-count:]
                logps = [scores[token].logprob for token, scores in zip(ids[-count:], token_scores, strict=True)]
                rows[-1]["prompt_suffix_log_likelihood"] = sum(logps)
                if request.prompt_score_tokenwise:
                    rows[-1]["prompt_suffix_logprobs"] = logps
            if request.logprobs is not None or request.logprob_token_ids:
                rows[-1]["sample_logprobs"] = [
                    scores[token].logprob for token, scores in zip(completion, sample.logprobs, strict=True)
                ]
                if request.logprobs or request.logprob_token_ids:
                    rows[-1]["token_logprobs"] = [
                        {token: score.logprob for token, score in scores.items()} for scores in sample.logprobs
                    ]
        return rows
