"""Exact token-prefix replay with delayed backwards through shared cache states."""
from collections import defaultdict
from copy import copy
from os.path import commonprefix

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache, LinearAttentionLayer


class DifferentiableLinearLayer(LinearAttentionLayer):
    """Preserve the delta-rule states as autograd values across branches."""

    # Route one-token continuations through the convolution path that can be differentiated.
    record_past = True

    def update_conv_state(self, states, state_idx=0, conv_kernel_size=None, **kwargs):
        previous = self.conv_states[state_idx]
        if previous is None:
            self.conv_kernel_size[state_idx] = conv_kernel_size
            full = states
        else:
            full = torch.cat((previous, states), dim=-1)
        tail = full[..., -self.conv_kernel_size[state_idx]:]
        self.conv_states[state_idx] = F.pad(tail, (self.conv_kernel_size[state_idx] - tail.shape[-1], 0))
        self.has_previous_state[state_idx] = True
        return full

    def update_recurrent_state(self, states, state_idx=0, **kwargs):
        self.recurrent_states[state_idx] = states
        return states


def new_cache(policy):
    cache = DynamicCache(config=policy.config.get_text_config())
    for layer in cache.layers:
        if type(layer) is LinearAttentionLayer:
            layer.__class__ = DifferentiableLinearLayer
            layer.record_past = True
    return cache


def map_cache(cache, transform):
    """Copy cache containers; transform only the tensors a continuation reads."""
    branch = copy(cache)
    branch.layers = [copy(layer) for layer in cache.layers]
    for layer in branch.layers:
        for field in ("keys", "values"):
            if (tensor := getattr(layer, field, None)) is not None:
                setattr(layer, field, transform(tensor))
        if isinstance(layer, LinearAttentionLayer):
            for field in ("conv_states", "recurrent_states"):
                setattr(layer, field, {index: transform(tensor) if tensor is not None else None
                                       for index, tensor in getattr(layer, field).items()})
            layer.conv_kernel_size = layer.conv_kernel_size.copy()
            layer.has_previous_state = layer.has_previous_state.copy()
    return branch


def output_logprobs(logits, targets, temperatures):
    values = logits.float() / temperatures[:, None, None]
    return values.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def leaf_loss(policy, cache, logits, batch, pad, objective):
    """Replay outgoing completion branches and score the first token at the parent."""
    max_length = max(len(call["completion_ids"]) for call, _ in batch)
    width = len(batch)
    device = policy.device
    sequences = [call["completion_ids"] for call, _ in batch]
    targets = torch.tensor([s + [pad] * (max_length - len(s)) for s in sequences], device=device)
    temperature = torch.tensor([call["temperature"] for call, _ in batch], device=device)
    first = logits.expand(width, -1, -1)
    if max_length > 1:
        branch = map_cache(cache, lambda t: t.expand(width, *t.shape[1:]))
        suffix = policy(input_ids=targets[:, :-1], past_key_values=branch,
                        use_cache=True, logits_to_keep=0).logits
        first = torch.cat((first, suffix), dim=1)
    probabilities = output_logprobs(first, targets, temperature)
    mask = torch.arange(max_length, device=device) < torch.tensor([len(s) for s in sequences], device=device)[:, None]
    return objective(probabilities, mask, batch), width * (max_length - 1)


def replay_tree(policy, actions, pad, objective, max_actions=4):
    """Backpropagate task-level loss once through each exact token prefix.

    A child reads detached cache leaves of its parent. After all descendants have
    accumulated gradients at those leaves, propagate the summed derivatives once
    through the parent forward. Keep at most one branch's forwards live at a time.
    """
    def node(group, offset, cache):
        shared = commonprefix([call["prompt_ids"] for call, _ in group])
        end = len(shared)
        if end != offset:
            ids = torch.tensor([shared[offset:]], device=policy.device)
            parent = policy(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            edges = []

            def leaf(tensor):
                detached = tensor.detach().requires_grad_(tensor.requires_grad)
                if tensor.requires_grad:
                    edges.append((tensor, detached))
                return detached

            cache = map_cache(parent.past_key_values, leaf)
            logits = leaf(parent.logits)
        children, terminals = defaultdict(list), []
        for action in group:
            prompt = action[0]["prompt_ids"]
            if len(prompt) == end:
                terminals.append(action)
            else:
                children[prompt[end]].append(action)
        total, tokens = 0.0, end - offset
        for index in range(0, len(terminals), max_actions):
            loss, computed = leaf_loss(policy, cache, logits, terminals[index:index + max_actions], pad, objective)
            loss.backward()
            total += float(loss.detach())
            tokens += computed
        for child in children.values():
            child_cache = map_cache(cache, lambda t: t) if cache is not None else None
            loss, computed = node(child, end, child_cache)
            total += loss
            tokens += computed
        if end != offset:
            gradients = [(source, detached.grad) for source, detached in edges if detached.grad is not None]
            if gradients:
                torch.autograd.backward(*zip(*gradients, strict=True))
        return total, tokens

    return node(actions, 0, new_cache(policy))
