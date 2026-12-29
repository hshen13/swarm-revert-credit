"""Stage D collection, held-out relay evaluation, and the fixed policy-change sample."""

import random
from functools import partial
from statistics import mean, pstdev

from . import ours_v4_train as stage_c
from .information import Bootstrap
from .ours_a13 import OUT, TOKEN_FIELDS, evaluate_rows, row_file
from .ours_a13_credit import task_evidence
from .ours_a13_relay import run_batch, run_item
from .ours_v3 import check_answer, read, source
from .ours_v3_credit import predict
from .ours_v4 import contains
from .ours_v4_credit import reader_writes, runtime_features
from .ours_v4_report import injection_effect
from .ours_v4_stage_a import ANNOTATION, annotations
from .runtime import SEED, write_json
from .scoring import qa_normalize, score_problem
from .tasks import stable_seed


def injections(base, step, items, *, out=OUT, arm="O"):
    chosen = random.Random(stable_seed(SEED, base, step, "inject")).sample(items, len(items) // 4)
    selected = {item.id: item for item in chosen}
    boards = {}
    for row in stage_c.prior_rows(base, step, out=out, arm=arm):
        if (item := selected.get(row["problem"])) is None:
            continue
        aliases = {qa_normalize(answer) for answer in item.answers} - {""}
        board = row["waves"][-1]["board"]
        terminals = [card for card in board if qa_normalize(card["value"]) in aliases]
        predecessor = next((card for card in board if card["wave"] > 0 and any(
            card["reader"] != terminal["reader"] and
            contains(card["value"], item.evidence[terminal["paragraph"]].partition("\n")[0])
            for terminal in terminals)), None)
        if predecessor is not None:
            boards[item.id] = {**predecessor, "wave": 0}
    return set(selected), boards


def rollout_batch(engine, batch, step, boards, *, train_answerer=False, triggered_relay=False):
    rows = run_batch(engine, [(item, replicate, {
        "label": f"C:train:{step}", "replay": True,
        "initial_board": (boards[item.id],) if item.id in boards else (),
        "train_answerer": train_answerer,
        "triggered_relay": triggered_relay,
    }) for item, replicate in batch], stage_c.WIDTH)
    if train_answerer:
        for (item, _), row in zip(batch, rows, strict=True):
            for wave in row["waves"]:
                if "answerer_samples" in wave:
                    score_answerer_group(item, row["em"], wave)
    return rows


def score_answerer_group(item, em, wave):
    samples = wave["answerer_samples"]
    wave["distinct_answerer_outputs"] = len({call["text"] for call in samples})
    final = wave["final_answerer"]
    continued = not final and samples[0]["text"].strip() == "MORE"
    malformed = 0
    for call in samples:
        text = call["text"].strip()
        if text == "MORE" and not final:
            call["reward"] = em if continued else None
        else:
            answer = check_answer(text)
            malformed += answer is None
            call["reward"] = score_problem(answer, item)[0]
    wave["malformed_answerer_samples"] = malformed
    kept = [call for call in samples if call["reward"] is not None]
    baseline = mean(call["reward"] for call in kept) if kept else None
    for call in samples:
        call["advantage"] = None if call["reward"] is None else call["reward"] - baseline


def answerer_credit(rows, *, unnormalized=False):
    observations = [wave for row in rows for wave in row["waves"] if "answerer_samples" in wave]
    groups = [wave["answerer_samples"] for wave in observations]
    kept = [call for group in groups for call in group if call["reward"] is not None]
    # A47 gives the answerer role its own positive reward mass across the update.
    normalizer = sum(call["reward"] for call in kept)
    stats = {"calls": len(groups), "samples": sum(map(len, groups)), "kept": len(kept),
             "calls_per_task": len(groups) / len(rows), "positive_mass": normalizer,
             "malformed": sum(wave["malformed_answerer_samples"] for wave in observations),
             "mean_abs_advantage": mean(abs(call["advantage"]) for call in kept) if kept else None,
             "distinct_outputs_per_call": [wave["distinct_answerer_outputs"] for wave in observations]}
    divisor = 1 if unnormalized else normalizer
    actions = [(row["problem"], call, call["advantage"] / divisor) for row in rows for wave in row["waves"]
               for call in wave.get("answerer_samples", ())
               if divisor and call["advantage"] is not None and call["completion_ids"]]
    if unnormalized:
        advantages = [call["advantage"] for call in kept if call["completion_ids"]]
        stats["advantages"] = {"mean": mean(advantages), "sd": pstdev(advantages),
                               "zero_share": mean(value == 0 for value in advantages)} if advantages else None
    return actions, stats


def d0_actions(base, *, out=OUT):
    directory = out / base / "D0/a"
    paths = [row_file(directory, item) for item in stage_c.problems()]
    actions = []
    for path in paths:
        for _, write in reader_writes(read(path)):
            call = write["call"]
            if call["completion_ids"]:
                actions.append(({**call, "sample_logprobs": [0.0] * len(call["completion_ids"])}, None))
    return actions, [source(path) for path in paths], {
        "encoded_length_differs": 0, "reconstructed_outputs": 0,
        "recovery_tokens": dict.fromkeys(TOKEN_FIELDS, 0),
    }


def probe(engine, base, items, folder, plain, *, train_answerer=False, triggered_relay=False):
    path = folder / "summary.json"
    if path.is_file():
        return
    assert engine.reset_cache()
    gold = dict(annotations({item.id for item in items}))
    unassisted, injected, inputs = [], [], [source(ANNOTATION)]
    for item in items:
        original = stage_c.row_path(base, "A3", stage_c.WIDTH, item.id, out=stage_c.SMOKE)
        inputs.append(source(original))
        row = read(original)
        if row.get("skipped"):
            injected.append(row)
            continue
        saved = row_file(folder, item)
        baseline = row_file(plain, item)
        if not saved.is_file():
            write_json(saved, run_item(engine, item, stage_c.WIDTH, label="A3",
                                       initial_board=row["waves"][0]["board_before"],
                                       train_answerer=train_answerer, triggered_relay=triggered_relay))
        injected.append(read(saved))
        unassisted.append(read(baseline))
        inputs.extend((source(saved), source(baseline)))
    actual = [row for row in injected if not row.get("skipped")]
    calls = [call for row in actual for call in stage_c.all_calls(row)]
    write_json(path, {**injection_effect(injected, unassisted, gold, Bootstrap.create(gold)),
                      "inputs": inputs, "inference_stack": engine.stack,
                      "gpu_seconds": sum(row["engine_seconds"] for row in actual),
                      **{key: sum(call[key] for call in calls) for key in TOKEN_FIELDS}})


def evaluate_relay(engine, base, arm, step, *, out=OUT):
    items = stage_c.problems()
    dest = out / base / arm / f"evaluation_{step}"
    triggered = arm in ("P", "B", "E", "F")
    answerer = arm in ("OA", "P", "B", "E", "F")
    evaluate_rows(engine, dest / "ungated", items, train_answerer=answerer, triggered_relay=triggered)
    if arm in ("O", "OA", "P"):
        evidence_for = partial(task_evidence, triggered_relay=True) if triggered else task_evidence
        critic = stage_c.fit_critic(base, step // 4 * 4, out=out, evidence_for=evidence_for,
                                    all_fixed_labels=True, arm=arm)
        threshold = read(stage_c.SMOKE / "summary.json")["bases"][base]["A4"]["c_star"]
        if critic["model"] is not None and threshold is not None:
            def gate(wave, write):
                return predict(critic["model"], [runtime_features(wave, write)])[0] > threshold

            evaluate_rows(engine, dest / "gated", items, gate=gate, gate_threshold=threshold,
                          train_answerer=answerer, triggered_relay=triggered)
    if arm in ("O", "OA", "P", "B", "E", "F"):
        probe(engine, base, items, dest / "injection_probe", dest / "ungated",
              train_answerer=answerer, triggered_relay=triggered)
