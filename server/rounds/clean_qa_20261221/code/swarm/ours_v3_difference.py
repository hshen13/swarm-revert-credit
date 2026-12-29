"""Frozen likelihood and backward difference credit for Amendment 10a."""
import argparse
from importlib.metadata import version
from math import expm1, isfinite
from time import monotonic

import numpy as np
from sklearn.metrics import roc_auc_score

from .episodes import body
from .ours_v3 import OUT as SMOKE, PLAN, board_text, problems, read, source
from .ours_v3_credit import BASES, OUT, cluster_correlation, gold_labels, oracle, rollout_signals
from .runtime import MODELS, ROOT, guarded, prompt_ids, snapshot, write_json

WIDTH = 16


def card_id(card):
    return card["wave"], card["reader"]


def without(board, key):
    return [card for card in board if card_id(card) != key]


def board_context(board):
    return f"\n\nBoard:{board_text(board)}\n\n"


def score_requests(row, item, prompts):
    """Enumerate only text likelihoods requested by 10a, using the registered role prompts."""
    assert item.task == "T1" and item.split in ("train", "dev") and row["width"] == WIDTH
    assert row["problem"] == item.id
    policy = item.policy_input()
    prefix = body(policy)
    shares = policy.policy_evidence(WIDTH)
    final = row["waves"][-1]["board"]
    requests = {}
    gold = "ANSWER: " + item.answers[0]

    def answerer(board):
        return prefix + board_context(board) + prompts["final"], gold

    requests["board",] = answerer(final)
    requests["empty",] = answerer([])
    for card in final:
        key = card_id(card)
        requests["drop", key] = answerer(without(final, key))

    contents = {(wave["wave"], write["reader"]): write["call"]["text"]
                for wave in row["waves"] for write in wave["readers"]
                if write["used"] and write["check"] == "posted"}
    assert set(contents) == {card_id(card) for card in final}
    for card in final:
        later = card_id(card)
        before = [other for other in final if other["wave"] < card["wave"]]
        reader = f"{prefix}\nYour evidence:\n{shares[card['reader']]}"

        def continuation(board):
            return reader + board_context(board) + prompts["reader"], contents[later]

        parents = [card_id(other) for other in before if other["reader"] != card["reader"]]
        if parents:
            requests["reader", later] = continuation(before)
            for earlier in parents:
                requests["edge", earlier, later] = continuation(without(before, earlier))
    return requests


def differences(row, likelihoods):
    final = row["waves"][-1]["board"]
    full, empty = likelihoods["board",], likelihoods["empty",]
    direct = {card_id(card): full - likelihoods["drop", card_id(card)] for card in final}
    propagated = direct.copy()
    edges = {key: [] for key in direct}
    for key, score in likelihoods.items():
        if key[0] == "edge":
            _, earlier, later = key
            delta = likelihoods["reader", later] - score
            edges[earlier].append((later, -expm1(-delta) if delta > 0 else 0.0))
    for key in sorted(direct, reverse=True):
        propagated[key] += sum(p * propagated[later] for later, p in edges[key])
    ordered = [(wave["wave"], write["reader"])
               for wave in row["waves"] for write in wave["readers"] if write["used"]]
    return {"direct": [direct.get(key, 0.0) for key in ordered],
            "propagated": [propagated.get(key, 0.0) for key in ordered],
            "board_likelihood": full, "empty_likelihood": empty,
            "additivity_gap": full - empty - sum(direct.values())}


class FrozenScorer:
    def __init__(self, base):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        started = monotonic()
        self.torch = torch
        model_path = snapshot(base)
        attention = MODELS[base]["training_attention"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.tokenizer.eos_token_id
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(min(1, 76_000_000_000 / torch.cuda.get_device_properties(0).total_memory))
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation=attention, local_files_only=True
        ).eval().to("cuda")
        self.load_seconds = monotonic() - started
        self.stack = {"framework": "transformers", "transformers": version("transformers"),
                      "torch": version("torch"), "dtype": "bfloat16", "attention": attention,
                      "model_revision": MODELS[base]["revision"], "prefix_cache": False,
                      "target_encoding": "visible text, no special tokens or terminating token"}

    def batch(self, examples):
        torch = self.torch
        total = max(len(p) + len(t) for p, t in examples)
        target_len = max(len(t) for _, t in examples)
        ids, attention, keep, targets = [], [], [], []
        for prompt, target in examples:
            n = len(prompt) + len(target)
            ids.append([self.pad] * (total - n) + prompt + target)
            attention.append([0] * (total - n) + [1] * n)
            keep.append([False] * (target_len - len(target)) + [True] * len(target))
            targets.append([self.pad] * (target_len - len(target)) + target)
        ids, attention, keep, targets = [torch.tensor(x, device=self.model.device)
                                         for x in (ids, attention, keep, targets)]
        pos = (attention.cumsum(-1) - 1).clamp_min(0)
        with torch.inference_mode():
            logits = self.model(input_ids=ids, attention_mask=attention, position_ids=pos,
                                logits_to_keep=target_len + 1, use_cache=False).logits[:, :-1].float()
            scored = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)
            return scored.masked_fill(~keep, 0).sum(-1).tolist()

    def score(self, row, item, prompts):
        start = monotonic()
        requests = score_requests(row, item, prompts)
        texts = list(dict.fromkeys(requests.values()))
        prefixes = {p: prompt_ids(self.tokenizer, p, system=prompts["system"]) for p in dict.fromkeys(p for p, _ in texts)}
        suffixes = {t: self.tokenizer.encode(t, add_special_tokens=False) for t in dict.fromkeys(t for _, t in texts)}
        encoded = {text: (prefixes[text[0]], suffixes[text[1]]) for text in texts}
        assert all(p and t for p, t in encoded.values())
        ordered = sorted(encoded, key=lambda text: sum(map(len, encoded[text])), reverse=True)
        scores = {}
        offset = 0
        while offset < len(ordered):
            length = sum(map(len, encoded[ordered[offset]]))
            size = min(16, max(1, 8192 // length))
            keys = ordered[offset:offset + size]
            offset += size
            started = monotonic()
            results = self.batch([encoded[key] for key in keys])
            duration = monotonic() - started
            for key, logp in zip(keys, results, strict=True):
                assert isfinite(logp)
                p, t = encoded[key]
                scores[key] = {"log_likelihood": logp, "prompt_tokens": len(p), "cached_prompt_tokens": 0,
                               "scored_tokens": len(t), "completion_tokens": 0,
                               "batch_wall_seconds": duration, "gpu_seconds": duration / len(keys)}
        likelihoods = {key: scores[value]["log_likelihood"] for key, value in requests.items()}
        aliases = {key: [] for key in scores}
        for key, text in requests.items():
            aliases[text].append(key)
        return {"problem": row["problem"], "replicate": row.get("replicate"),
                **differences(row, likelihoods), "wall_seconds": monotonic() - start,
                "gpu_seconds": sum(c["gpu_seconds"] for c in scores.values()),
                "logs": [{"requests": aliases[text], **score} for text, score in scores.items()],
                "unique_forwards": len(scores)}


def stage_path(base):
    return OUT / base / "stage_a2"


def stage_collect(base):
    batch = problems()
    paths = [SMOKE / base / "b16" / f"{p.id.replace(':', '_')}.json" for p in batch]
    dest = stage_path(base)
    if all((dest / path.name).is_file() for path in paths):
        return
    scorer = FrozenScorer(base)
    prompts = read(PLAN)["prompts"]
    write_json(dest / "engine.json", {"inference_stack": scorer.stack, "load_seconds": scorer.load_seconds})
    for item, path in zip(batch, paths, strict=True):
        output = dest / path.name
        if not output.is_file():
            row = scorer.score(read(path), item, prompts)
            write_json(output, {**row, "source": source(path)})
            print(f"{base} {item.id} {row['unique_forwards']} scores in {row['wall_seconds']:.2f} s", flush=True)


def stage_result(base, cutoff):
    dest = stage_path(base)
    tasks = problems()
    paths = [(item, dest / f"{item.id.replace(':', '_')}.json") for item in tasks]
    complete = [(item, path) for item, path in paths if path.is_file()]
    n = len(complete)
    if not n:
        return {"tasks": 0, "expected": len(tasks), "c1": cutoff, "gate": "pending"}
    labels_path = ROOT / "data/raw/musique_dev.jsonl"
    labels = gold_labels("dev", {item.id for item, _ in complete})
    pairs = {name: [] for name in ("direct", "propagated")}
    posted = []
    gaps, seconds, wall = [], [], []
    for item, path in complete:
        score = read(path)
        rollout = read(ROOT / score["source"]["path"])
        gold, _ = oracle(rollout, item, labels[item.id])
        signals = rollout_signals(rollout)
        for name in pairs:
            x = np.array(score[name])
            pairs[name].append((x - x.mean(), gold))
        for d, c, (_, is_posted, used), g in zip(score["direct"], score["propagated"], signals, gold, strict=True):
            if is_posted:
                posted.append((g, d, c, rollout["em"], used))
        gaps.append(score["additivity_gap"])
        seconds.append(score["gpu_seconds"])
        wall.append(score["wall_seconds"])
    gold, direct, propagated, outcome, used = (map(np.asarray, zip(*posted, strict=True)) if posted else
                                              (np.array([]),) * 5)
    auc = {name: float(roc_auc_score(gold, scores)) if len(set(gold)) == 2 else None
           for name, scores in zip(("direct", "propagated", "outcome", "chain_use"),
                                   (direct, propagated, outcome, used), strict=True)}
    correlation = {name: cluster_correlation(pair) for name, pair in pairs.items()}
    value = correlation["propagated"]["r"]
    gate = "incomplete" if n != len(tasks) else "passed" if value is not None and value > cutoff else "failed"
    return {"tasks": n, "expected": len(tasks), "reader_outputs": sum(len(y) for _, y in pairs["direct"]),
            "posted": len(posted), "c1": cutoff, "gate": gate, "correlation": correlation, "auc": auc,
            "negative_non_gold": int(sum(direct[~gold.astype(bool)] < 0)), "non_gold": int(sum(~gold.astype(bool))),
            "gap_mean": float(np.mean(gaps)), "gap_mae": float(np.mean(np.abs(gaps))),
            "scoring_gpu_seconds": float(sum(seconds)), "scoring_wall_seconds": float(sum(wall)),
            "load_seconds": read(dest / "engine.json")["load_seconds"],
            "inputs": [source(path) for path in (labels_path, dest / "engine.json", *[p for _, p in complete])]}


def stage_measurement(base):
    cutoff = read(OUT / "stage_a.json")["results"][base][str(WIDTH)]["credit"]["C1"]["r"]
    return stage_result(base, cutoff)


def training_scores(base, rows, items, dest):
    scorer = FrozenScorer(base)
    prompts = read(PLAN)["prompts"]
    stats = {}
    for row in rows:
        key = row["problem"], row["replicate"]
        path = dest / "difference" / f"{key[0].replace(':', '_')}_{key[1]}.json"
        if path.is_file():
            stats[key] = read(path)
        else:
            stats[key] = scorer.score(row, items[key[0]], prompts)
            write_json(path, stats[key])
    return stats, scorer.load_seconds, scorer.stack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "gate"))
    parser.add_argument("base", choices=BASES)
    args = parser.parse_args()
    if args.action == "collect":
        stage_collect(args.base)
    elif stage_measurement(args.base)["gate"] != "passed":
        raise SystemExit(3)


if __name__ == "__main__":
    guarded(main)
