"""The delayed backwards must carry gradients through Qwen's recurrent and KV states."""
import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from swarm.policy import completion_logprobs, use_pytorch_delta_rule
from swarm.prefix_replay import replay_tree


class PrefixReplayTests(unittest.TestCase):
    def test_hybrid_gradient_matches_independent_replay(self):
        torch.manual_seed(7)
        use_pytorch_delta_rule()
        config = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, linear_num_value_heads=4, linear_num_key_heads=2,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        )
        config._attn_implementation = "sdpa"
        policy = get_peft_model(Qwen3_5ForCausalLM(config),
                                LoraConfig(r=2, lora_alpha=4, target_modules=["o_proj", "down_proj"], lora_dropout=0))
        prompts = [[1, 2, 3], [1, 2, 3], [1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 9], [1, 2, 3, 4, 9], [1, 2, 10]]
        targets = [[14, 27, 6], [6], [31, 42, 19, 20], [14, 21], [23], [49, 51, 9]]
        actions = [({"prompt_ids": p, "completion_ids": t, "temperature": 0.7}, i / 4 - 0.4)
                   for i, (p, t) in enumerate(zip(prompts, targets, strict=True))]
        parameters = [p for p in policy.parameters() if p.requires_grad]
        loss = -sum(weight * completion_logprobs(policy, call["prompt_ids"], call["completion_ids"],
                                                 call["temperature"]).sum() for call, weight in actions)
        loss.backward()
        expected = torch.cat([p.grad.flatten() for p in parameters])
        policy.zero_grad(set_to_none=True)

        def objective(logp, mask, batch):
            weights = logp.new_tensor([weight for _, weight in batch])[:, None]
            return -(logp * weights)[mask].sum()

        actual, computed = replay_tree(policy, actions, 0, objective)
        observed = torch.cat([p.grad.flatten() for p in parameters])
        torch.testing.assert_close(observed, expected, rtol=2e-4, atol=2e-5)
        self.assertAlmostEqual(actual, loss.item(), places=5)
        self.assertEqual(computed, 20)
