"""Synthetic journal tests. Never connect to a tokenizer, checkpoint or serving engine."""
from copy import deepcopy
import unittest
from unittest.mock import patch
if __package__:
    from . import verify as v
else:
    import verify as v


def fixture(signal=.006):
    i, h = v.ident, v.digest
    q, repo, rev, stops = i.MODELS["qwen"]
    pin = i.RECEIPTS["wiki", "S-s1"]
    a = dict(adapter_id=1, receipt_sha256=pin,
             source={i.CONFIG: h(0), i.WEIGHT: h(1)}, export={i.CONFIG: h(0), i.WEIGHT: h(2)},
             proof=dict(tensors=256, tensor_map_sha256=h(3), prefix="base_model.model.model.layers.",
                        serving_prefix="base_model.model.model.language_model.layers."))
    profile = dict(schema=1, model="qwen", base=q, repo=repo, model_revision=rev, dataset="wiki",
                   mode="reader", run="S-s1", caps=[32, 16], train_answerer=False,
                   runtime_sha256=i.RUNTIMES["qwen", "wiki"], identity_sha256=v.IDENTITY,
                   tokenizer_sha256=i.FILES["qwen"]["tokenizer.json"],
                   model_files_sha256=h(i.FILES["qwen"]), adapter=a, adapter_sha256=h(2),
                   source_adapter_sha256=h(1), tokenizer=dict(stops=stops, tokenizer_class="Mock",
                   backend_sha256=h(4), chat_template_sha256=h(5), probe_sha256=h(6),
                   bos=None, eos=stops[0], pad=None))
    stack = dict(i.stack_expected("qwen"), cache_block_size=16, gpu_memory_utilization=.45)
    live = dict(deepcopy(profile), scripted=False, inference_stack=stack)
    m = []
    for idx in range(64):
        s, j = divmod(idx, 8)
        slot = [s, (s+4)%8, s+8, s+8, (s+1)%8, None, (s+2)%8+8, None][j]
        role = ["source", "other", "source", "source", "other", "answerer", "other", "answerer"][j]
        m.append(dict(request_id=f"s55-{idx:02d}", role=role, slot=slot, source_slots=[s, s+8],
                      prompt_tokens=27+idx, completion_tokens=2+idx%4, prompt_sha256=h([idx]),
                      completion_sha256=h([0, idx])))
    hf = dict(runs={}, wall_seconds=1., run=profile["run"], receipt_sha256=pin,
              source_adapter_sha256=h(1), runtime_sha256=profile["runtime_sha256"],
              model_revision=rev, manifest_sha256=h(m), policy_sha256=v.POLICY)
    records = dict(hf=hf, identity=live)
    policy = v.activation.policy()["active_roles"]
    for mode in v.activation.RUNS:
        rows, active, prompts = [], 0, []
        for x in m:
            flag = x["role"] in policy[mode]
            n = x["completion_tokens"]
            prompts.extend(range(x["prompt_tokens"], x["prompt_tokens"]+n))
            active += flag*n
            rows.append(dict(deepcopy(x), adapter=flag, logp=[-1 + flag*signal]*n))
        if mode.startswith("hf_"):
            hf["runs"][mode] = rows
            continue
        slots = dict(adapter_in_slot=True, nonzero_modules=2, available_modules=3,
                     modules=["alpha", "beta"], architecture="Mock") if active else None
        b = dict(requests=len(prompts), decoded=len(prompts), waves=5, prompt=sum(prompts),
                 adapted=active, cached=32, initial_cached=0, elapsed_wall_seconds=1.)
        records[mode] = dict(rows=rows, budget=b, slots=slots)
    return m, profile, records


class VerifyTests(unittest.TestCase):
    def test_original_decisions_preserved(self):
        for status in ("pass", "fail", "inconclusive"):
            m, p, r = fixture(0 if status == "inconclusive" else .006)
            if status == "fail":
                r["mix"]["rows"][0]["logp"] = [-1.]*2
            runs = dict(r["hf"]["runs"], **{k: r[k]["rows"] for k in v.SERVE})
            expected = v.activation.audit(m, runs, manifest_sha256=v.digest(m))
            before = v.digest([m, p, r])
            with patch.object(v, "MANIFEST", v.digest(m)):
                got = v.audit(m, p, r)
            self.assertEqual(got, expected)
            self.assertEqual(got["status"], status)
            self.assertEqual(before, v.digest([m, p, r]))

    def test_production_pin_and_thresholds(self):
        m, p, r = fixture()
        with self.assertRaises(ValueError):
            v.audit(m, p, r)
        with patch.object(v, "MANIFEST", v.digest(m)):
            with patch.object(v.activation, "MIN_SIGNAL", .002), self.assertRaises(ValueError):
                v.audit(m, p, r)
            m.reverse()
            with self.assertRaises(ValueError):
                v.audit(m, p, r)

    def test_malformed_journals(self):
        for bad in ("out_of_order", "lost", "hf", "slot", "modules", "slot_drift", "off",
                    "adapter", "hf_flag", "inverted", "answerer", "token", "role", "nonfinite",
                    "stack", "base", "receipt", "caps", "manifest", "policy", "checkpoint",
                    "wall", "cached", "initial", "remaining", "count", "wave", "prompt", "mask"):
            m, p, r = fixture()
            b = r["on"]["budget"]
            if bad == "out_of_order": r["on"] = r.pop("on")
            if bad == "lost": del r["off_repeat"]
            if bad == "hf": del r["hf"]["runs"]["hf_off"]
            if bad == "slot": r["on"]["slots"]["adapter_in_slot"] = False
            if bad == "modules": r["on"]["slots"]["modules"] = ["alpha", "alpha"]
            if bad == "slot_drift": r["inverse"]["slots"]["modules"][1] = "gamma"
            if bad == "off": r["off"]["slots"] = r["on"]["slots"]
            if bad == "adapter": r["mix"]["rows"][0]["adapter"] = 1
            if bad == "hf_flag": r["hf"]["runs"]["hf_off"][0]["adapter"] = True
            if bad == "inverted": r["inverse_repeat"]["rows"][0]["adapter"] = True
            if bad == "answerer": r["readers"]["rows"][5]["adapter"] = True
            if bad == "token": r["mix"]["rows"][0]["logp"].pop()
            if bad == "role": r["mix"]["rows"][0]["role"] = "other"
            if bad == "nonfinite": r["mix"]["rows"][0]["logp"][0] = float("nan")
            if bad == "stack": r["identity"]["inference_stack"]["enable_prefix_caching"] = False
            if bad == "base": r["identity"]["scripted"] = True
            if bad == "receipt": r["hf"]["receipt_sha256"] = "f"*64
            if bad == "caps": p["caps"][0] += 1
            if bad == "manifest": r["hf"]["manifest_sha256"] = "f"*64
            if bad == "policy": r["hf"]["policy_sha256"] = "f"*64
            if bad == "checkpoint": r["hf"]["source_adapter_sha256"] = "f"*64
            if bad == "wall": r["hf"]["wall_seconds"] = float("inf")
            if bad == "cached": b["initial_cached"] = 33
            if bad == "initial": b["initial_cached"] = b["cached"] = b["prompt"]
            if bad == "remaining": b["cached"] = b["prompt"]
            if bad == "count": b["decoded"] -= 1
            if bad == "wave": b["waves"] = 4
            if bad == "prompt": b["prompt"] -= 1
            if bad == "mask": b["adapted"] = 0
            with self.subTest(bad), patch.object(v, "MANIFEST", v.digest(m)), self.assertRaises(ValueError):
                v.audit(m, p, r)


if __name__ == "__main__":
    unittest.main()
