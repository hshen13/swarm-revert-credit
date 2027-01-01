"""Use python -B -I -S audit81/test_mini81.py -q or --demo. No tensor library."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

spec = importlib.util.spec_from_file_location('m', Path(__file__).with_name('mini81.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

# Only a scalar per nominal tensor. Dimensions exercise the checks and are
# not intended to reproduce the shapes of individual real attention heads.
class Scalar:
    def __init__(self, shape, value):
        self.shape = tuple(shape)
        self.value = value


def fake(t, nonnegative):
    m.require(math.isfinite(t.value) and (not nonnegative or t.value >= 0), 'invalid tensor values')
    return t.value.hex()


class Fixture:
    def __init__(self, payload=None):
        if payload is None:
            entries = []
            for i in range(42):
                for j, module in enumerate(m.MODULES):
                    category = 'self_attn' if j < 4 else 'mlp'
                    width = (2048,256,256,2048,6144,6144,6144)[j]
                    for k, ab in enumerate('AB'):
                        name = f'base_model.model.model.layers.{i}.{category}.{module}.lora_{ab}.default.weight'
                        shape = (16,2048) if not k else (width,16)
                        if module == 'down_proj':
                            shape = (16,width) if not k else (2048,16)
                        entries.append([name, shape, (len(entries)+1)/8192, 0, 0., 0.])
            payload = json.dumps([2e-5, entries])
        lr, entries = json.loads(payload)
        self.named = [(name, Scalar(shape, value)) for name,shape,value,_,_,_ in entries]
        self.groups = [dict(params=[p for _,p in self.named], lr=lr, betas=(.9,.999),
                            weight_decay=.01, eps=1e-8)]
        self.state = {p:dict(step=step, exp_avg=Scalar(shape, a), exp_avg_sq=Scalar(shape, b))
                      for (_,p),(_,shape,_,step,a,b) in zip(self.named, entries, strict=True)}

    def dump(self):
        entries = []
        for n,p in self.named:
            s = self.state[p]
            entries.append([n,p.shape,p.value,s['step'],s['exp_avg'].value,s['exp_avg_sq'].value])
        return json.dumps([self.groups[0]['lr'],entries], sort_keys=True, allow_nan=False)

    def update(self, flip=False):
        g = self.groups[0]
        a,b = g['betas']
        for i,p in enumerate(g['params']):
            slot = self.state[p]
            slot['step'] += 1
            t = slot['step']
            grad = (i + 1) / 1024 * (1 if (i+t) % 3 else -1)
            if flip and i == 3:
                grad = -grad
            u = slot['exp_avg'].value = a * slot['exp_avg'].value + (1-a) * grad
            v = slot['exp_avg_sq'].value = b * slot['exp_avg_sq'].value + (1-b) * grad**2
            p.value *= 1 - g['lr'] * g['weight_decay']
            p.value -= g['lr'] * (u / (1-a**t)) / (math.sqrt(v / (1-b**t)) + g['eps'])

    def capture(self):
        return m._snapshot(self.named, self.groups, self.state, fake, m.TOY)


def paired():
    f = Fixture()
    f.update()
    origin = f.capture()
    payload = f.dump()
    h = Fixture(payload)
    restored = h.capture()
    f.update()
    h.update()
    pins = dict(protocol=m.digest('fixture'), checkpoint=m.digest(payload),
                next_inputs=m.digest('common-gradient'), next_rng=m.digest('deterministic'))
    return (origin, restored, f.capture(), h.capture()), pins


def demo():
    route, pins = paired()
    result = m._verify(*route, pins, pins.copy(), m.TOY)
    return dict(result, model_calls=0, real_parameters=0, simulated_states=588)


class Check(unittest.TestCase):
    def setUp(self):
        self.f = Fixture()
        self.f.update()
        self.saved = self.f.capture()
        self.g = Fixture(self.f.dump())
        self.p, self.q = self.g.groups[0]['params'][0:4:2]

    def test_serialized_continuation(self):
        out = demo()
        self.assertEqual((out['mode'],out['step_before'],out['step_after']), (m.TOY,1,2))

    def test_fixture_in_live_gate(self):
        route, pins = paired()
        with self.assertRaisesRegex(ValueError, 'state record'):
            m.compare(*route, expected=pins, observed=pins)

    def test_moments_wrong_same_shape(self):
        x,y = self.g.state[self.p], self.g.state[self.q]
        x['exp_avg'],y['exp_avg'] = y['exp_avg'],x['exp_avg']
        now = self.g.capture()
        self.assertEqual(now['weights'], self.saved['weights'])
        self.assertNotEqual(now['slots'], self.saved['slots'])
        pins = {k:m.digest(k) for k in m.PINS}
        with self.assertRaisesRegex(ValueError,'before next step'):
            m._verify(self.saved, now, self.saved, self.saved, pins, pins.copy(), m.TOY)

    def test_optimizer_order(self):
        self.g.groups[0]['params'].reverse()
        altered = self.g.capture()
        self.assertNotEqual(altered['settings'],self.saved['settings'])
        self.assertEqual(altered['slots'],self.saved['slots'])

    def test_optimizer_options(self):
        self.g.groups[0]['lr'] = 1e-6
        self.assertNotEqual(self.g.capture()['settings'],self.saved['settings'])

    def test_wrong_source(self):
        route, pins = paired()
        for k in m.PINS:
            with self.subTest(pin=k), self.assertRaisesRegex(ValueError,'binding mismatch'):
                m._verify(*route,pins,dict(pins,**{k:'7'*64}),m.TOY)

    def test_duplicate_name_and_qwen_count(self):
        self.g.named[2] = self.g.named[0]
        with self.assertRaisesRegex(ValueError,'duplicate'):
            self.g.capture()
        self.f.named = self.f.named[:256]
        with self.assertRaisesRegex(ValueError,'incomplete MiniCPM'):
            self.f.capture()

    def test_rank(self):
        self.p.shape = (8,2048)
        with self.assertRaisesRegex(ValueError,'adapter layout'):
            self.g.capture()

    def test_nan_or_negative_second_moment(self):
        for v in (-1., math.nan):
            self.g.state[self.p]['exp_avg_sq'].value = v
            with self.assertRaisesRegex(ValueError,'invalid tensor values'):
                self.g.capture()

    def test_step_counter(self):
        self.g.state[self.p]['step'] += 1
        with self.assertRaisesRegex(ValueError,'unequal optimizer steps'):
            self.g.capture()

    def test_slot_set(self):
        del self.g.state[self.p]
        with self.assertRaisesRegex(ValueError,'missing or stale'):
            self.g.capture()

    def test_wrong_slot_dimensions(self):
        self.g.state[self.p]['exp_avg_sq'].shape = (2048,16)
        with self.assertRaisesRegex(ValueError,'moment shape'):
            self.g.capture()

    def test_disagreement_only_after_restart(self):
        self.f.update()
        self.g.update(True)
        pins = {k:m.digest(k) for k in m.PINS}
        with self.assertRaisesRegex(ValueError,'after next step'):
            m._verify(self.saved, self.saved.copy(), self.f.capture(),self.g.capture(),pins,pins,m.TOY)

    def test_no_new_weights(self):
        self.g.update()
        final = dict(self.g.capture(), weights=self.saved['weights'])
        pins = {k:m.digest(k) for k in m.PINS}
        with self.assertRaisesRegex(ValueError,'no effective update'):
            m._verify(self.saved,self.saved.copy(),final,final.copy(),pins,pins,m.TOY)


if __name__ == '__main__':
    if sys.argv[1:] == ['--demo']:
        print(json.dumps(demo(), sort_keys=True))
    else:
        unittest.main()
