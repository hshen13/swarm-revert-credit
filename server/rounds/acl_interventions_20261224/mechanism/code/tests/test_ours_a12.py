"""Checks for Amendment 12 replay and task shards."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from swarm.ours_a12 import disable_unused_gemma_kv_writes, minibatches, right_padded_replay, score_norms
from swarm.ours_a42 import qwen_serving_adapter
from swarm.policy import completion_logprobs, use_pytorch_delta_rule
from swarm.runtime import ROOT


class ReplayTests(unittest.TestCase):
    def test_padded_scores_and_independent_lora_norms(self):
        use_pytorch_delta_rule()
        torch.manual_seed(3)
        config = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, linear_num_value_heads=4, linear_num_key_heads=2,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        )
        config._attn_implementation = "sdpa"
        backbone = Qwen3_5ForCausalLM(config)
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy = get_peft_model(backbone, LoraConfig(
            r=2, lora_alpha=4, target_modules=["o_proj", "down_proj"], lora_dropout=0))
        parameters = [p for p in policy.parameters() if p.requires_grad]
        with torch.no_grad():
            for name, parameter in policy.named_parameters():
                if ".lora_B." in name:
                    parameter.normal_(std=0.01)
        batch = [({"prompt_ids": prompt, "completion_ids": completion, "temperature": 0.7}, 1.0)
                 for prompt, completion in [([1, 2, 3], [11, 12]), ([1, 8, 3, 20, 22], [15, 23, 4])]]
        independent, norms = [], []
        for call, _ in batch:
            score = completion_logprobs(policy, call["prompt_ids"], call["completion_ids"], 0.7)
            independent.append(score.detach())
            derivative = torch.autograd.grad(score.sum(), parameters)
            norms.append(sum(value.square().sum() for value in derivative).item())
        padded, mask = right_padded_replay(policy, batch, 0)
        torch.testing.assert_close(padded[mask], torch.cat(independent))
        torch.testing.assert_close(torch.tensor(score_norms(policy, batch, 0, "right")), torch.tensor(norms))

    def test_rollouts_of_a_task_stay_in_one_shard(self):
        rows = [{"problem": str(problem)} for _ in range(4) for problem in range(8)]
        call = {"completion_ids": [2]}
        actions = {str(problem): [(call, 1.0), (call, 0.0)] for problem in range(8)}
        shards = minibatches(rows, actions)
        self.assertEqual([tasks for tasks, _ in shards], [["0", "1"], ["2", "3"], ["4", "5"], ["6", "7"]])
        self.assertEqual([len(examples) for _, examples in shards], [2] * 4)

    def test_gemma_replay_without_unused_kv_writes(self):
        from transformers import AutoModelForCausalLM, Gemma4UnifiedConfig, Gemma4UnifiedTextConfig

        torch.manual_seed(3)
        text_config = Gemma4UnifiedTextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=8,
            layer_types=["sliding_attention", "full_attention"],
        )
        config = Gemma4UnifiedConfig(text_config=text_config, vision_config=None, audio_config=None)
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy = get_peft_model(model, LoraConfig(
            r=2, lora_alpha=4, target_modules=["k_proj", "o_proj", "down_proj"]))
        batch = [({"prompt_ids": prompt, "completion_ids": output, "temperature": 0.7}, 1.0)
                 for prompt, output in [([1, 2, 3], [11, 12]), ([1, 8, 3, 20, 22], [15, 23, 4])]]
        ids = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            for name, parameter in policy.named_parameters():
                if ".lora_B." in name:
                    parameter.normal_(std=0.01)
            before = policy(input_ids=ids, use_cache=False, return_shared_kv_states=True)
        self.assertEqual(set(before.shared_kv_states), {"sliding_attention", "full_attention"})
        norms = score_norms(policy, batch, 0, "right")

        disable_unused_gemma_kv_writes(policy)

        with torch.no_grad():
            after = policy(input_ids=ids, use_cache=False, return_shared_kv_states=True)
        self.assertFalse(after.shared_kv_states)
        torch.testing.assert_close(after.logits, before.logits, rtol=0, atol=0)
        self.assertEqual(score_norms(policy, batch, 0, "right"), norms)

    def test_qwen_serving_export_preserves_trainer_checkpoint(self):
        with TemporaryDirectory(dir=ROOT / "adapters") as temporary:
            checkpoint = Path(temporary)
            config = checkpoint / "adapter_config.json"
            config.write_text('{"r": 16}\n')
            weights = "adapter_model.safetensors"
            base = "base_model.model.model.layers.0.mlp.down_proj"
            state = {f"{base}.lora_A.weight": torch.tensor([[1.0, 2.0]]),
                     f"{base}.lora_B.weight": torch.tensor([[3.0]])}
            save_file(state, checkpoint / weights, metadata={"format": "pt"})
            export = qwen_serving_adapter(checkpoint)
            expected = {name.replace(".model.layers.", ".model.language_model.layers."): tensor
                        for name, tensor in state.items()}
            torch.testing.assert_close(load_file(export / weights), expected)
            torch.testing.assert_close(load_file(checkpoint / weights), state)
            self.assertEqual((export / config.name).read_bytes(), config.read_bytes())
            self.assertEqual(qwen_serving_adapter(checkpoint), export)
