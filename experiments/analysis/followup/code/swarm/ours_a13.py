from . import ours_v4_train as stage_c

QWEN, GEMMA = stage_c.BASES

TOKEN_FIELDS = ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")
