"""MiniCPM5-2B restart diagnostic: check parameter-name to AdamW slot bindings.

Observe existing in-memory objects only. Never open a checkpoint or load data.
No production qualification is generated. Bind both processes and the serialized
checkpoint to independently verified, immutable records outside this helper.
"""
from hashlib import sha256
import json
import math
import re

REVISION = '42433e90dad95123ab87729fd7011e7110629556'
MODULES = ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
LIVE = 'observed-tensors'
TOY = 'synthetic-scalars'
FIELDS = ('revision','mode','parameters','elements','step','layout','settings','weights','slots')
PINS = ('protocol','checkpoint','next_inputs','next_rng')
SLOTS = {'step','exp_avg','exp_avg_sq'}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(x):
    data = json.dumps(x, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    return sha256(data).hexdigest()


def pin(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def layout():
    return {
        f'base_model.model.model.layers.{i}.{"self_attn" if j < 4 else "mlp"}.{m}.lora_{letter}.default.weight': letter
        for i in range(42) for j,m in enumerate(MODULES) for letter in 'AB'
    }


def _snapshot(named, groups, state, encode, mode):
    require(mode in (LIVE, TOY), 'mode')
    required = layout()
    objects, shapes, weights = {}, {}, {}
    total = 0
    for name, p in named:
        require(name in required and name not in shapes and id(p) not in objects, 'duplicate or unknown parameter')
        shape = tuple(p.shape)
        require(len(shape) == 2 and all(type(i) is int and i > 0 for i in shape)
                and shape[0 if required[name] == 'A' else 1] == 16, 'adapter layout')
        total += math.prod(shape)
        shapes[name] = shape
        objects[id(p)] = name
        weights[name] = encode(p, False)
    require(required.keys() == shapes.keys() and len(shapes) == 588 and total == 25116672,
            'incomplete MiniCPM layout')
    require({id(p) for p in state} == set(objects), 'missing or stale slot')
    order, history, steps = [], {}, set()
    for group in groups:
        names = []
        for p in group['params']:
            name = objects.get(id(p))
            require(name is not None and name not in history, 'bad group membership')
            slot = state[p]
            require(set(slot) == SLOTS and not group.get('amsgrad'), 'unexpected optimizer state')
            values = []
            for key in ('exp_avg', 'exp_avg_sq'):
                t = slot[key]
                require(tuple(t.shape) == shapes[name], 'moment shape')
                values.append(encode(t, key == 'exp_avg_sq'))
            step = slot['step']
            if mode == LIVE:
                require(step.ndim == 0, 'scalar step required')
                values.append(encode(step, False))
                step = step.item()
            require(type(step) in (int, float) and math.isfinite(step) and step == int(step)
                    and 0 < step <= 2**31, 'step counter')
            steps.add(int(step))
            history[name] = values
            names.append(name)
        require(names and ('param_names' not in group or list(group['param_names']) == names),
                'bad named group')
        order.append((names, {k:v for k,v in group.items() if k != 'params'}))
    require(history.keys() == shapes.keys() and len(steps) == 1, 'incomplete or unequal optimizer steps')
    return dict(revision=REVISION, mode=mode, parameters=len(shapes), elements=total,
                step=steps.pop(), layout=digest(shapes), settings=digest(order),
                weights=digest(weights), slots=digest(history))


def observe(policy, optimizer):
    """In the frozen trainer only, after a dense AdamW step, with no concurrent mutation.
    Call at save, fresh reload and after the common next step on both routes.
    No forward, update, file I/O or torch import occurs at module import time.
    """
    import torch
    require(type(optimizer) is torch.optim.AdamW, 'expected ordinary AdamW')
    def encode(t, nonnegative):
        require(torch.is_tensor(t) and t.is_floating_point(), 'floating tensor required')
        x = t.detach().contiguous().cpu()
        require(torch.isfinite(x).all().item() and (not nonnegative or (x >= 0).all().item()),
                'invalid tensor values')
        raw = x.reshape(-1).view(torch.uint8).numpy().tobytes()
        return (str(t.dtype), str(t.device), list(t.shape), sha256(raw).hexdigest())
    named = [(n,p) for n,p in policy.named_parameters() if p.requires_grad]
    return _snapshot(named, optimizer.param_groups, optimizer.state, encode, LIVE)


def _verify(saved, restored, uninterrupted, continued, expected, observed, mode):
    # Provenance must be fixed externally, including all non-optimizer state.
    require(set(expected) == set(PINS) and all(pin(v) for v in expected.values())
            and len(set(expected.values())) == len(PINS), 'reference bindings')
    require(expected == observed, 'replay binding mismatch')
    for entry in (saved, restored, uninterrupted, continued):
        require(set(entry) == set(FIELDS) and entry['revision'] == REVISION and entry['mode'] == mode
                and type(entry['parameters']) is int and entry['parameters'] == 588
                and type(entry['elements']) is int and entry['elements'] == 25116672
                and type(entry['step']) is int and 0 < entry['step'] <= 2**31
                and all(pin(entry[k]) for k in ('layout','settings','weights','slots')), 'state record')
    require(saved == restored, 'restart differs before next step')
    require(uninterrupted == continued, 'restart differs after next step')
    require(saved['step'] + 1 == continued['step'] and saved['layout'] == continued['layout']
            and saved['settings'] == continued['settings'], 'unexpected transition')
    require(all(saved[k] != continued[k] for k in ('weights','slots')), 'no effective update')
    return dict(mode=mode, trace=digest([expected,saved,restored,uninterrupted,continued]),
                parameters=saved['parameters'], step_before=saved['step'], step_after=continued['step'])


def compare(saved, restored, uninterrupted, continued, *, expected, observed):
    """Exact restart equivalence on a controlled single dense step. Never a qualification receipt."""
    return _verify(saved, restored, uninterrupted, continued, expected, observed, LIVE)
