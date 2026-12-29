"""vLLM adapter for Amendment 31's two generation budgets."""

from transformers import AutoTokenizer
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from .ours_a31 import TokenLimits, delimiter


class ThinkingAndPostLimits(AdapterLogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        tokenizer = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer, local_files_only=True)
        self.closer = delimiter(tokenizer, "</think>")
        self.opener = delimiter(tokenizer, "<think>")
        self.stop = tokenizer.eos_token_id

    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        args = params.extra_args or {}
        thinking = args.get("swarm_thinking_token_limit")
        if thinking is None:
            return None
        return TokenLimits(self.closer, self.opener, self.stop, thinking, args["swarm_visible_token_limit"])
