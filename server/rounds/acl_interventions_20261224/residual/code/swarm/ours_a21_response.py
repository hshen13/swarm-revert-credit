"""Fixed-batch response measurement and its prospective prediction seal."""

from collections import Counter, defaultdict, deque
from math import exp, sqrt
from statistics import mean, stdev
from time import monotonic

from . import alias_scoring
from . import ours_a21 as law
from .ours_a12 import load_trainer, minibatches, replay, training_replay_batches
from .ours_v3 import read, source
from .ours_v4 import VALUE_PROMPTS, answer_request
from .runtime import ROOT, write_json
from .training import ppo_loss, token_advantages

OUT = law.OUT / "B"
SEAL = law.OUT / "PREDICTIONS_A21B.json"
FIT = ("E1", "E2")
TEST = ("E3", "E4", "E5", "E6", "E7")
STEPS = (1, 8)
CONTRASTS = {"P1 VALUE − NONE": ("P1", "value", "none", ("a",)),
             "P2 VALUE − NONE": ("P2", "value", "none", ("a",)),
             "P3 exact − sentence": ("P3", "exact", "sentence", ("c", "d")),
             "P3 exact − echo": ("P3", "exact", "echo", ("c", "e")),
             "P3 exact − NONE": ("P3", "exact", "none", ("c",)),
             "P4 gold": ("P4", "gold", None, ())}


def batch():
    rows = read(law.ROLLOUT)["rows"]
    assert len(rows) == 64 and set(Counter(row["problem"] for row in rows).values()) == {4}
    items = {item.id: item for item in law.stage_d.train_items(dict.fromkeys(row["problem"] for row in rows))}
    return rows, items


def final_board_request(item, row, cards):
    return answer_request(item.policy_input(), row["episode"], row["waves"][-1]["wave"],
                          cards, True, VALUE_PROMPTS, prime=True)


def sync_query(tokenizer, item, request, cards, index):
    prefix = law.request_ids(tokenizer, request)
    aliases = list(dict.fromkeys(item.answers))
    actions = {}
    for alias in aliases:
        action = law.candidate(tokenizer, prefix, f"ANSWER: {alias}")
        actions.setdefault(tuple(action["completion_ids"]), (action, []))[1].append(alias)
    on_board = set(law.aliases_on_board(aliases, cards))
    return ([action for action, _ in actions.values()],
            (index, [bool(on_board.intersection(names)) for _, names in actions.values()]))


def board_queries(tokenizer, rows, items, *, include_empty_factual=False, include_edits=True, card_only=False):
    queries, boards, edits, shared_children = [], {}, {}, {}
    for row in rows:
        item = items[row["problem"]]
        episode = row["episode"]
        final = row["waves"][-1]
        board = final["board"]
        writes = {(wave["wave"], write["reader"]): write for wave, write in law.stage_d.reader_writes(row)}
        active = [(wave, reader) for (wave, reader), write in writes.items() if write["posted"]]
        keys = {(card["wave"], card["reader"]): i for i, card in enumerate(board)}
        def enqueue(cards):
            request = final_board_request(item, row, cards)
            actions, selection = sync_query(tokenizer, item, request, cards, len(queries))
            queries.append(actions)
            return selection

        if active or include_empty_factual:
            boards[episode] = enqueue(board)
        for wave, reader in active if include_edits else ():
            root = keys[wave, reader]
            remove, shared = ({root}, set()) if card_only else law.cone(board, writes, root)
            edits[episode, wave, reader] = enqueue([card for i, card in enumerate(board) if i not in remove])
            shared_children[episode, wave, reader] = shared
    return queries, boards, edits, shared_children


def probabilities(scores, selection):
    index, sync = selection
    p = [exp(logp) for logp in scores[index]]
    return sum(p), sum(weight for weight, exact in zip(p, sync, strict=True) if exact)


def score_sequences(policy, pad, actions, *, tokenwise=False, base=law.QWEN):
    import torch

    out = {}
    started = monotonic()
    with torch.no_grad():
        for group in training_replay_batches(base, list(zip(actions, range(len(actions)), strict=True))):
            values, mask = replay(policy, group, pad, "right")
            scores = ([row[keep].cpu().tolist() for row, keep in zip(values, mask, strict=True)] if tokenwise
                      else values.masked_fill(~mask, 0).sum(dim=-1).cpu().tolist())
            out.update((index, score) for (_, index), score in zip(group, scores, strict=True))
    elapsed = monotonic() - started
    return [out[index] for index in range(len(actions))], {"wall_seconds": elapsed,
            "gpu_seconds": elapsed, "cached_prompt_tokens": 0,
            "prompt_tokens": sum(len(action["prompt_ids"]) for action in actions),
            "completion_tokens": sum(len(action["completion_ids"]) for action in actions)}


def removal_data(tokenizer, rows, items):
    queries, boards, edits, shared_children = board_queries(tokenizer, rows, items)

    def fallback(groups):
        policy, _, _, pad = load_trainer(law.QWEN)
        scores, _ = score_sequences(policy, pad, [call for group in groups for call in group])
        stream = iter(scores)
        return [[next(stream) for _ in group] for group in groups]

    scored = alias_scoring.score(law.QWEN, None, queries, OUT, fallback)
    results = [probabilities(scored["log_scores"], board) for board in (*boards.values(), *edits.values())]
    factual = dict(zip(boards, results[:len(boards)], strict=True))
    edited = dict(zip(edits, results[len(boards):], strict=True))
    return {"factual": factual, "edits": [{"episode": key[0], "wave": key[1], "reader": key[2],
                                           "scores": result, "shared_children": sorted(shared_children[key])}
                                          for key, result in edited.items()],
            "score_details": scored, "inputs": [source(law.AMENDMENT), source(law.ROLLOUT),
                                                source(ROOT / "data/musique/train.jsonl")]}


def collect_weights(rows, items, observations, scored):
    factual = scored["factual"]
    edited = {(edit["episode"], edit["wave"], edit["reader"]): edit["scores"] for edit in scored["edits"]}
    removal, sync = [], []
    for row, wave, write in observations:
        key = row["episode"], wave["wave"], write["reader"]
        a, b = (x - y for x, y in zip(factual[key[0]], edited[key], strict=True)) if key in edited else (0., 0.)
        removal.append(a)
        sync.append(b)
    weights = law.fixed_advantages(rows, observations, removal, sync)
    lengths = [len(write["call"]["completion_ids"]) for _, _, write in observations]
    classes = law.observation_classes(observations, items)
    return {"weights": weights, "shares": {est: law.share(values, lengths, classes) for est, values in weights.items()},
            "reader_outputs": len(lengths), "zero_token_outputs": lengths.count(0),
            "removal_boards": len(edited), "shared_child_events": sum(len(edit["shared_children"])
                                                                    for edit in scored["edits"]),
            "shared_children": len({(edit["episode"], child)
                                    for edit in scored["edits"] for child in edit["shared_children"]})}


def probe_scores(policy, pad, probes):
    entries = [call for probe in probes for call in probe["candidates"].values()]
    scores, timing = score_sequences(policy, pad, entries)
    stream = iter(scores)
    return [{key: next(stream) for key in probe["candidates"]} for probe in probes], timing


def contrasts(probes, old, new):
    changes = defaultdict(list)
    candidate_changes = []
    for probe, previous, measured in zip(probes, old, new, strict=True):
        delta = {key: measured[key] - previous[key] for key in measured}
        candidate_changes.append(delta)
        for name, (kind, yes, no, _) in CONTRASTS.items():
            if probe["type"] == kind:
                changes[name].append(delta[yes] - (delta[no] if no else 0.0))
    return ({name: {"mean": mean(values), "se": stdev(values) / sqrt(len(values)) if len(values) >= 2 else None,
                    "n": len(values)} for name, values in changes.items()}, candidate_changes)


def optimize(policy, optimizer, parameters, pad, rows, weighted, old, steps, *, base=law.QWEN):
    import torch

    batches = minibatches(rows, weighted)
    if steps == 1:
        batches = [([task for tasks, _ in batches for task in tasks],
                    [entry for _, calls in batches for entry in calls])]
    metrics = []
    for epoch in range(steps // len(batches)):
        for tasks, actions in batches:
            started = monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.
            for group in training_replay_batches(base, actions):
                values, mask = replay(policy, group, pad, "right")
                sampled = values[mask]
                previous = (sampled.detach() if steps == 1 else
                            values.new_tensor([lp for call, _ in group for lp in old[id(call)]]))
                weights = token_advantages(values, mask, group)
                loss = ppo_loss(sampled, previous, weights).sum() / 64
                loss.backward()
                loss_total += float(loss.detach())
            if not actions:
                for parameter in parameters:
                    parameter.grad = torch.zeros_like(parameter)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = monotonic() - started
            metrics.append({"epoch": epoch + 1, "tasks": tasks, "loss": loss_total, "gradient_norm": float(norm),
                            "prompt_tokens": sum(len(call["prompt_ids"]) for call, _ in actions),
                            "completion_tokens": sum(len(call["completion_ids"]) for call, _ in actions),
                            "cached_prompt_tokens": 0, "wall_seconds": elapsed, "gpu_seconds": elapsed})
    return metrics


def cell_path(est, steps):
    return OUT / f"{est}_S{steps}.json"


def prepare_probes():
    path = OUT / "probes.json"
    if not path.is_file():
        write_json(path, law.build_probes(law.tokenize_qwen()))
    return path


def run(mode):
    import torch

    fit = mode == "B-fit"
    if fit:
        assert (law.OUT / "A.json").is_file()
        assert not any(cell_path(est, steps).exists() for est in TEST for steps in STEPS)
    else:
        sealed = source(SEAL)
        with (ROOT / "STATE.md").open() as state:
            assert any(sealed["sha256"] in line for line in deque(state, maxlen=120)), (
                "Predictions must be hashed in STATE before testing")
        for entry in read(SEAL)["inputs"]:
            assert source(ROOT / entry["path"]) == entry, "A sealed input changed"

    rows, items = batch()
    observations = law.reader_observations(rows)
    if fit:
        prepare_probes()
        if not (OUT / "removals.json").is_file():
            write_json(OUT / "removals.json", removal_data(law.tokenize_qwen(), rows, items))
        if not (OUT / "shares.json").is_file():
            weight_data = collect_weights(rows, items, observations, read(OUT / "removals.json"))
            weight_data["inputs"] = [source(OUT / "removals.json"), source(law.ROLLOUT)]
            write_json(OUT / "shares.json", weight_data)
    probes = read(OUT / "probes.json")["probes"]
    advantages = read(OUT / "shares.json")["weights"]
    policy, initial_optimizer, params, pad = load_trainer(law.QWEN)
    initial = [param.detach().clone() for param in params]
    learning_rate = initial_optimizer.defaults["lr"]
    calls = [write["call"] for _, _, write in observations if write["call"]["completion_ids"]]
    base_path = OUT / "base.json"
    if not base_path.is_file():
        assert fit
        old, cost = score_sequences(policy, pad, calls, tokenwise=True)
        before, probe_cost = probe_scores(policy, pad, probes)
        write_json(base_path, {"old": old, "scores": before, "old_cost": cost, "probe_cost": probe_cost,
                               "inputs": [source(OUT / "probes.json"), source(law.ROLLOUT)]})
    base = read(base_path)
    old = {id(call): score for call, score in zip(calls, base["old"], strict=True)}
    for est in FIT if fit else TEST:
        weights = defaultdict(list)
        for (row, _, write), advantage in zip(observations, advantages[est], strict=True):
            weights[row["problem"]].append((write["call"], advantage))
        for steps in STEPS:
            path = cell_path(est, steps)
            if path.is_file():
                continue
            with torch.no_grad():
                for param, saved in zip(params, initial, strict=True):
                    param.copy_(saved)
            optimizer = torch.optim.AdamW(params, lr=learning_rate)
            metrics = optimize(policy, optimizer, params, pad, rows, weights, old, steps)
            after, cost = probe_scores(policy, pad, probes)
            measured, changes = contrasts(probes, base["scores"], after)
            write_json(path, {"estimator": est, "steps": steps, "contrasts": measured,
                              "optimizer_steps": metrics, "probe_cost": cost, "probe_changes": changes,
                              "inference_stack": {"framework": "transformers", "torch": torch.__version__,
                                                  "dtype": str(policy.dtype), "padding": "right",
                                                  "model_revision": law.snapshot(law.QWEN).name},
                              "inputs": [source(base_path), source(OUT / "shares.json"),
                                         *([] if fit else [source(SEAL)])]})
            print(f"A21 {est} S={steps} saved.", flush=True)


def covariate(name, shares, steps):
    cols = CONTRASTS[name][3]
    if not cols:
        return None
    first, *rest = cols
    return steps * (shares[first]["share"] - sum(shares[key]["share"] for key in rest))


def seal():
    assert not any(cell_path(est, steps).exists() for est in TEST for steps in STEPS)
    share_table = read(OUT / "shares.json")["shares"]
    cells = [read(cell_path(est, steps)) for est in FIT for steps in STEPS]
    slopes, fitted = {}, {}
    for name, (_, _, _, cols) in CONTRASTS.items():
        if not cols:
            continue
        values = [(covariate(name, share_table[cell["estimator"]], cell["steps"]),
                   cell["contrasts"][name]["mean"]) for cell in cells]
        norm = sum(x * x for x, _ in values)
        slopes[name] = sum(x * y for x, y in values) / norm if norm else None
        fitted[name] = [{"S_times_share": x, "observed": y} for x, y in values]
    predictions = {}
    for estimator in TEST:
        for steps in STEPS:
            predictions[f"{estimator}_S{steps}"] = {
                name: covariate(name, share_table[estimator], steps) * slope
                for name, slope in slopes.items() if slope is not None}
    result = {"slopes": slopes, "fit": fitted, "predictions": predictions,
              "p4": "scored descriptively because the registration specifies no share for this probe",
              "inputs": [source(law.AMENDMENT), source(OUT / "shares.json"), source(OUT / "probes.json"),
                         source(OUT / "base.json"), *(source(cell_path(est, steps)) for est in FIT for steps in STEPS)]}
    if SEAL.is_file():
        assert read(SEAL) == result, "Cannot revise the sealed predictions"
    else:
        write_json(SEAL, result)
    return source(SEAL)
