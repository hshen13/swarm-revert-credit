from .engine import Engine

def qualified_engine(key, prefix_cache, **options):
    from gc import collect as collect_garbage
    import torch

    for attempt in range(1, 4):
        try:
            return Engine(key, prefix_cache=prefix_cache, **options)
        except RuntimeError as error:
            if "memory profiling" not in str(error).lower() or attempt == 3:
                raise
            print(f"vLLM memory profiling failed on attempt {attempt}", flush=True)
        collect_garbage()
        torch.cuda.empty_cache()
