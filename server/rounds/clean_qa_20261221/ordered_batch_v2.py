"""vLLM 0.30.0 V1 synchronous submission barrier for one offline engine."""
def submit(llm, prompts, sampling_params, *, lora_request=None, use_tqdm=False):
    # Only the caller owns the offline engine. Block scheduling while requests
    # enter the same FIFO, so CPU arrival timing cannot split a wave.
    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise RuntimeError("Cannot submit a new wave with work outstanding")
    rpc = engine.engine_core.call_utility
    rpc("pause_scheduler", "keep", False)
    try:
        request_ids = llm.enqueue(prompts, sampling_params, lora_request=lora_request,
                                  use_tqdm=use_tqdm)
    finally:
        rpc("resume_scheduler")
    outputs = llm.wait_for_completion(use_tqdm=use_tqdm)
    # enqueue returns internal IDs. The supported engine appends an 8-character
    # random suffix. RequestOutput restores the external decimal request IDs.
    import re
    external = []
    for req in request_ids:
        m = re.fullmatch(r"([0-9]+)(?:-[a-fA-F0-9]{8})?", req)
        if m is None:
            raise RuntimeError("Unexpected vLLM request identifier")
        external.append(m.group(1))
    if (len(request_ids) != len(prompts) or len(set(external)) != len(prompts)
            or [out.request_id for out in outputs] != external):
        raise RuntimeError("vLLM output order or multiplicity mismatch")
    for prompt, out in zip(prompts, outputs, strict=True):
        if list(prompt["prompt_token_ids"]) != list(out.prompt_token_ids):
            raise RuntimeError("vLLM prompt mismatch")
    return outputs
