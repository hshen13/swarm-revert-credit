"""Cap a generated I6 card within the attempt's single vLLM request."""
from functools import lru_cache

from transformers import AutoTokenizer
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from .ours_v2 import CARD_CLOSE, CardStop


class CardLimitProcessor(AdapterLogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        tokenizer = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer, local_files_only=True)
        self.closing = tokenizer.encode(CARD_CLOSE, add_special_tokens=False)
        self.decode_piece = lru_cache(maxsize=8192)(lambda token: tokenizer.decode(token, skip_special_tokens=False))

    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        limit = (params.extra_args or {}).get("swarm_card_token_limit")
        return CardStop(self.decode_piece, self.closing, limit) if limit else None
