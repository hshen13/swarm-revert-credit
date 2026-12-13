"""vLLM sampling conditioned on one fixed first output token."""

from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class FirstTokenProcessor(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        first_token = (params.extra_args or {}).get("swarm_force_first_token")
        if first_token is None:
            return None

        def force(output_ids, logits):
            if not output_ids:
                logits.fill_(float("-inf"))
                logits[first_token] = 0
            return logits

        return force
