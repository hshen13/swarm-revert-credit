
def alias_request_batches(engine, requests):
    # Bound scoring submissions by the engine's token and sequence limits.
    token_limit = engine.stack["max_num_batched_tokens"]
    sequence_limit = engine.stack["max_num_seqs"]
    batch, tokens = [], 0
    for request in requests:
        size = len(request.input_ids) + request.cap
        if batch and (len(batch) >= sequence_limit or tokens + size > token_limit):
            yield batch
            batch, tokens = [], 0
        batch.append(request)
        tokens += size
    if batch:
        yield batch
