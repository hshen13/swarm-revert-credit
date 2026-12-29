"""Stage D baseline collection and policy updates."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from os import environ
from shutil import rmtree
from statistics import mean
from time import monotonic

from . import (ours_a19_ablation as ablation, ours_a19_atgrpo as atgrpo, ours_a19_cosac as cosac,
               ours_a19_lead as lead, ours_a19_mappo as mappo, ours_v4_train as stage_d)
from .information import Bootstrap
from .ours_a12 import load_trainer, replay, resident_engine, select_adapter, training_replay_batches
from .ours_a13 import QWEN, TOKEN_FIELDS, evaluate_rows, row_file
from .ours_a13_relay import run_batch
from .ours_a16 import PROCESSOR, p_injections
from .ours_a19_c3 import collect_actions as c3_actions
from .ours_a19_credit import drmas_advantages, grpo_advantages, magrpo_advantages, maxrl_advantages
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import PLAN as REFERENCE_PLAN, check_answer, read, reference_request, reference_result, source
from .ours_v4_report import scores
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds
from .tasks import stable_seed

OUT = ROOT / "results/train_a19" / QWEN
ADAPTERS = ROOT / "adapters/train_a19" / QWEN
UPDATES = 8
GROUP_SIZE = 4
EVALUATIONS = (4, 8)
CAP = 4 * 3600
JOINT_POLICY_GRADIENT = {"BL-MAGRPO": magrpo_advantages, "BL-MaxRL": maxrl_advantages}
DRMAS_RERUN = "BL-DrMAS-r2"
ARMS = (*JOINT_POLICY_GRADIENT, "BL-C3", "BL-DrMAS", "BL-ATGRPO", "BL-LEAD", "BL-SHARP", "BL-CCPO", "BL-COSAC",
        "BL-1GRPO", "BL-MAPPO", DRMAS_RERUN)


def task_groups(task_ids, step, group_size):
    # The four consecutive F updates share a block of 64 tasks. Traverse
    # the same block in order while replacing some tasks with replications.
    tasks_per_update = len(task_ids) // group_size
    offset = ((step - 1) % group_size) * tasks_per_update
    return task_ids[offset:offset + tasks_per_update]


def one_agent_batch(engine, indexed, width):
    plan = read(REFERENCE_PLAN)
    requests = []
    for item, replicate, options in indexed:
        request = reference_request(QWEN, "no_thinking", item, plan)
        seed = stable_seed(request.seed, options["label"], item.id, replicate) if options["replay"] else request.seed
        requests.append(replace(request, adapter=True, seed=seed, logprobs=0 if options["replay"] else None))
    rows = []
    for (item, replicate, options), call in zip(indexed, engine.generate(requests), strict=True):
        row = reference_result("no_thinking", item, call)
        row.update(replicate=replicate, seconds=call.get("sequence_end", call["end"]) - call["start"])
        if options["replay"]:
            row["call"].update({key: call[key] for key in ("prompt_ids", "completion_ids", "sample_logprobs")})
        rows.append(row)
    return rows


def collect(engine, arm, step, *, out=OUT, answerer_samples=1, run_name=None, seed_offset=0,
            benchmark=stage_d.MUSIQUE, task_limit=None, wave1_only=False):
    dest = out / (run_name or arm) / f"update_{step}"
    path = dest / "rollout.json"
    if path.is_file():
        return read(path)
    started = monotonic()
    task_ids = stage_d.task_ids(step, "F", benchmark)
    items = stage_d.train_items(task_ids, benchmark)
    chosen, injections = (p_injections(QWEN, step, items)
                          if benchmark == stage_d.MUSIQUE and arm != "BL-1GRPO" else (set(), {}))
    by_id = {item.id: item for item in items}
    group_size = 1 if arm in ("BL-C3", "BL-ATGRPO", "BL-MAPPO") else GROUP_SIZE
    selected = task_groups(task_ids, step, group_size)[:task_limit]
    indexed = [(by_id[task], replicate, {
        "label": f"C:train:{step}",
        "replay": True,
        "train_answerer": True,
        "answerer_samples": answerer_samples,
        "triggered_relay": True,
        **({"wave1_only": True} if wave1_only else {}),
        "initial_board": (injections[task],) if task in injections else (),
    }) for task in selected for replicate in range(group_size)]
    rows, elapsed = [], 0.0
    for offset in range(0, len(indexed), GROUP_SIZE):
        batch_path = dest / "batches" / f"{offset:02}.json"
        if not batch_path.is_file():
            before = monotonic()
            batch_runner = {"BL-ATGRPO": atgrpo.collect_batch, "BL-1GRPO": one_agent_batch}.get(arm, run_batch)
            seed_options = {"seed_offset": seed_offset} if seed_offset else {}
            batch = batch_runner(engine, indexed[offset:offset + GROUP_SIZE], stage_d.WIDTH, **seed_options)
            write_json(batch_path, {"rows": batch, "gpu_seconds": monotonic() - before})
        saved = read(batch_path)
        rows.extend(saved["rows"])
        elapsed += saved["gpu_seconds"]
    by_problem = defaultdict(set)
    calls = []
    for row in rows:
        generated = stage_d.all_calls(row)
        if "atgrpo_groups" in row:
            calls.extend(call for group in row["atgrpo_groups"] for call in group["alternatives"])
        else:
            calls.extend(generated)
        by_problem[row["problem"]].add(tuple(call["text"] for call in generated))
    result = {"rows": rows, "group_size": group_size,
              "injection_chosen": sorted(chosen.intersection(selected)),
              "injected": sorted(set(injections).intersection(selected)),
              "distinct_outputs": {problem: len(outputs) for problem, outputs in by_problem.items()},
              "gpu_seconds": elapsed, "wall_seconds": elapsed, "this_link_wall_seconds": monotonic() - started,
              "inference_stack": engine.stack,
              **{key: sum(call[key] for call in calls) for key in TOKEN_FIELDS}}
    if seed_offset:
        result["seed_offset"] = seed_offset
    write_json(path, result)
    rmtree(dest / "batches")
    return result


def joint_actions(rows, advantage_fn):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem"]].append(row)
    result = []
    for group in groups.values():
        advantages = advantage_fn([row["em"] for row in group])
        for row, advantage in zip(group, advantages, strict=True):
            result.extend((call, advantage) for call in stage_d.all_calls(row) if call["completion_ids"])
    return result


def drmas_actions(rows, *, penalize_content_rejections=False):
    groups = defaultdict(list)
    for row in rows:
        invalid = 0
        active = []
        for wave in row["waves"]:
            for write in wave["readers"]:
                active.append((write["reader"], write["call"]))
                if penalize_content_rejections:
                    invalid += write["check"] not in ("posted", "none")
                else:
                    invalid += write["check"] == "format"
            if wave["answerer"] is not None:
                call = wave["answerer_samples"][0]
                legal_more = not wave["final_answerer"] and call["text"].strip() == "MORE"
                invalid += not (legal_more or check_answer(call["text"]) is not None)
                active.append(("answerer", call))
        reward = row["em"] - 0.01 * invalid
        groups[row["problem"]].extend((slot, reward, call) for slot, call in active)
    actions = []
    for group in groups.values():
        weights = drmas_advantages([(slot, reward) for slot, reward, _ in group])
        actions.extend((call, weight) for (_, _, call), weight in zip(group, weights, strict=True)
                       if call["completion_ids"])
    return actions


def policy_gradient_step(policy, optimizer, parameters, pad, padding, rows, advantage_fn):
    return policy_step(policy, optimizer, parameters, pad, padding, joint_actions(rows, advantage_fn), len(rows))


def policy_step(policy, optimizer, parameters, pad, padding, actions, divisor, *, kl_coefficient=None,
                sampled_trajectory_gradient=False, old_logp=None, kl_divisor=None, dual_clip=None, base=QWEN):
    import torch

    from .training import ppo_loss, token_advantages

    started = monotonic()
    optimizer.zero_grad(set_to_none=True)
    loss_total, kl_total = 0.0, 0.0
    for batch in training_replay_batches(base, actions):
        if kl_coefficient:
            with torch.no_grad(), policy.disable_adapter():
                reference, _ = replay(policy, batch, pad, padding)
        logp, mask = replay(policy, batch, pad, padding)
        sum_tokens = kl_coefficient is None or sampled_trajectory_gradient
        if old_logp is not None:
            old = torch.cat([old_logp[id(call)] for call, _ in batch]).to(logp.device)
            advantage = token_advantages(logp, mask, batch)
            pg = ppo_loss(logp[mask], old, advantage, dual_clip=dual_clip)
            if not sum_tokens:
                lengths = mask.sum(dim=-1)
                pg = pg / lengths.repeat_interleave(lengths)
            loss = pg.sum() / divisor
        elif sum_tokens:
            # At the snapshot policy the clipped trajectory ratio is one. Its
            # derivative is the token-log-probability sum (or mean for GSPO).
            weights = logp.new_tensor([weight for _, weight in batch])
            loss = -((logp * mask).sum(dim=-1) * weights).sum() / divisor
        else:
            # A single synchronized step uses the unchanged trainer as its old policy.
            advantage = logp.new_tensor([weight for _, weight in batch]).unsqueeze(-1)
            pg = ppo_loss(logp, logp.detach(), advantage)
            loss = ((pg * mask).sum(dim=-1) / mask.sum(dim=-1)).sum() / divisor
        if kl_coefficient:
            log_ratio = (reference - logp).masked_fill(~mask, 0)
            kl = (log_ratio.expm1() - log_ratio).sum(dim=-1) / mask.sum(dim=-1)
            normalizer = kl_divisor or (len(actions) if sampled_trajectory_gradient else divisor)
            loss = loss + kl_coefficient * kl.sum() / normalizer
            kl_total += float(kl.detach().sum()) / normalizer
        loss.backward()
        loss_total += float(loss.detach())
    if not actions and old_logp is not None:
        for parameter in parameters:
            parameter.grad = torch.zeros_like(parameter)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = monotonic() - started
    return {"loss": loss_total, "gradient_norm": float(norm), "actions": len(actions),
            "gpu_seconds": elapsed, "wall_seconds": elapsed,
            **({"dual_clip": dual_clip} if old_logp is not None and dual_clip is not None else {}),
            **({"mean_kl": kl_total, "kl_coefficient": kl_coefficient} if kl_coefficient is not None else {}),
            "prompt_tokens": sum(len(call["prompt_ids"]) for call, _ in actions),
            "completion_tokens": sum(len(call["completion_ids"]) for call, _ in actions),
            "cached_prompt_tokens": 0}


@dataclass
class PolicyBatch:
    actions: list
    divisor: int
    kl_coefficient: float | None = None
    sampled_trajectory_gradient: bool = False
    dual_clip: float | None = None

    def step(self, trainer, padding, actions, **options):
        return policy_step(*trainer, padding, actions, self.divisor, kl_coefficient=self.kl_coefficient,
                           sampled_trajectory_gradient=self.sampled_trajectory_gradient,
                           dual_clip=self.dual_clip, **options)


def prepare_policy_batch(engine, arm, step, folder, rollout, *, benchmark=stage_d.MUSIQUE):
    rows = rollout["rows"]
    destination = folder / f"update_{step}"
    credit = {}
    divisor, coefficient, trajectory = len(rows), None, False
    dual_clip = None
    if arm == "BL-C3":
        items = {item.id: item for item in stage_d.train_items([row["problem"] for row in rows], benchmark)}
        actions, credit = c3_actions(engine, items, rows, destination)
        coefficient = (read(folder / f"update_{step - 1}/summary.json")["optimizer_step"]["next_kl_coefficient"]
                       if step > 1 else 0.01)
        divisor = max(1, len(actions))
    elif arm in ("BL-DrMAS", DRMAS_RERUN):
        actions = drmas_actions(rows, penalize_content_rejections=arm == "BL-DrMAS")
        divisor, coefficient = max(1, len(actions)), 0.01
    elif arm == "BL-ATGRPO":
        actions = atgrpo.actions(rows)
        divisor = 4 * sum(len(row["atgrpo_groups"]) for row in rows)
        coefficient = 0.0
    elif arm == "BL-LEAD":
        items = {item.id: item for item in stage_d.train_items(dict.fromkeys(row["problem"] for row in rows), benchmark)}
        judged = lead.judge_rollouts(engine, items, rows, destination)
        credit = {field: judged[field] for field in (*TOKEN_FIELDS, "gpu_seconds", "wall_seconds")}
        credit["judge_calls"] = len(judged["calls"])
        credit["parsable_judges"] = sum(call["parsable"] for call in judged["calls"])
        actions = lead.actions(rows, judged["labels"], (step - 1) / (UPDATES - 1))
        coefficient, trajectory = 0.001, True
    elif arm in ("BL-SHARP", "BL-CCPO"):
        items = {item.id: item for item in stage_d.train_items(dict.fromkeys(row["problem"] for row in rows), benchmark)}
        solo = arm == "BL-CCPO"
        seed_options = {"seed_offset": rollout["seed_offset"]} if rollout.get("seed_offset") else {}
        outcomes, credit = ablation.measure(engine, items, rows, destination, solo=solo, **seed_options)
        if solo:
            previous = read(folder / f"update_{step - 1}/summary.json") if step > 1 else {}
            actions, history = ablation.ccpo_actions(rows, outcomes, previous.get("credit", {}).get("history", {}))
            credit["history"] = history
        else:
            actions = ablation.sharp_actions(rows, outcomes)
    elif arm == "BL-1GRPO":
        actions = joint_actions(rows, grpo_advantages)
        coefficient = 0.04
    elif arm == "BL-COSAC":
        items = {item.id: item for item in stage_d.train_items(dict.fromkeys(row["problem"] for row in rows), benchmark)}
        actions, credit = cosac.collect_actions(engine, items, rows, destination)
        divisor, coefficient = max(1, len(actions)), 0.001
        dual_clip = 3.0
    else:
        actions = joint_actions(rows, JOINT_POLICY_GRADIENT[arm])
    return PolicyBatch(actions, divisor, coefficient, trajectory, dual_clip), credit


def next_c3_kl(coefficient, mean_kl, actions):
    error = max(-0.2, min(0.2, mean_kl / 0.1 - 1))
    return coefficient * (1 + error * actions / 10000)


def optimize_arm(engine, trainer, padding, arm, step, folder, rollout, critic=None, *, benchmark=stage_d.MUSIQUE):
    if arm == "BL-MAPPO":
        rows = rollout["rows"]
        items = {item.id: item for item in stage_d.train_items([row["problem"] for row in rows], benchmark)}
        return mappo.train(engine, trainer, padding, critic, items, rows), {}
    batch, credit = prepare_policy_batch(engine, arm, step, folder, rollout, benchmark=benchmark)
    update = batch.step(trainer, padding, batch.actions)
    if arm == "BL-C3":
        update["next_kl_coefficient"] = next_c3_kl(batch.kl_coefficient, update["mean_kl"], len(batch.actions))
    return update, credit


def evaluate(engine, arm, destination):
    items = stage_d.problems()
    if arm != "BL-1GRPO":
        evaluate_rows(engine, destination, items, train_answerer=True, triggered_relay=True)
        return
    path = destination / "summary.json"
    if path.is_file():
        return
    assert engine.reset_cache()
    rows = []
    for item in items:
        saved = row_file(destination, item)
        if not saved.is_file():
            row, = one_agent_batch(engine, [(item, 0, {"replay": False})], 1)
            write_json(saved, row)
        rows.append(read(saved))
    write_json(path, {"tasks": len(rows), "accuracy": scores(rows, Bootstrap.create(item.id for item in items)),
                      "timing": {"task": {"mean": mean(row["seconds"] for row in rows)}},
                      "inference_stack": engine.stack, "reference_settings": source(REFERENCE_PLAN),
                      **{key: sum(row["call"][key] for row in rows) for key in TOKEN_FIELDS}})


def completed(arm, *, out=OUT):
    dest = out / arm
    return ((dest / f"update_{UPDATES}/summary.json").is_file()
            and all((dest / f"evaluation_{step}/ungated/summary.json").is_file() for step in EVALUATIONS))


def remaining(arm):
    holds = gpu_holds(ROOT / "logs", f"train_a19_{QWEN}_{arm}_link*.log")
    return max(0, CAP - sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds) - 16)


def cell(arm, *, run_name=None, out=OUT, adapters=ADAPTERS, complete=completed,
         link_env="SWARM_A19_LINK_SECONDS", optimize=optimize_arm, benchmark=stage_d.MUSIQUE, seed_offset=0,
         evaluation_steps=EVALUATIONS):
    import torch

    from .ours_a42 import OUT as ADAPTER_CHECK

    run_name = run_name or arm
    if benchmark == stage_d.MUSIQUE:
        if complete(run_name):
            return
    else:
        from .ours_a25_train import grid_completed

        out = ROOT / "results/a27" / benchmark / QWEN if out == OUT else out
        adapters = ROOT / "adapters/train_a27" / benchmark / QWEN if adapters == ADAPTERS else adapters
        if grid_completed(run_name, out=out):
            return
    assert read(ADAPTER_CHECK / QWEN / "summary.json")["passed"]
    padding_check = read(ROOT / "results/train_a13" / QWEN / "padding.json")
    assert padding_check["passed"]
    padding = padding_check["selected"]
    arm_results, arm_adapters = out / run_name, adapters / run_name
    step_done = max((step for step in range(1, UPDATES + 1)
                     if (arm_results / f"update_{step}/summary.json").is_file()), default=0)
    started = monotonic()
    limit = int(environ[link_env])
    previous = arm_adapters / f"update_{step_done}" if step_done else None
    trainer = load_trainer(QWEN, previous, resume_optimizer=step_done < UPDATES and arm != "BL-MAPPO")
    critic = mappo.attach(trainer, previous, step_done < UPDATES) if arm == "BL-MAPPO" else None
    engine = resident_engine(QWEN, training=True, async_scheduling=False, logits_processors=[PROCESSOR])
    export = None

    def evaluate_step(step):
        if benchmark == stage_d.MUSIQUE:
            evaluate(engine, arm, arm_results / f"evaluation_{step}/ungated")
        else:
            from .ours_a25_train import evaluate_checkpoint

            evaluate_checkpoint(engine, run_name, step, out=out, benchmark=benchmark)

    try:
        if previous:
            export = qwen_serving_adapter(previous)
            select_adapter(engine, export, step_done)
        if step_done in evaluation_steps:
            evaluate_step(step_done)
        for step in range(step_done + 1, UPDATES + 1):
            if step > 1 and arm not in ("BL-C3", "BL-COSAC"):
                last = read(arm_results / f"update_{step - 1}/summary.json")["training_gpu_seconds"]
                if monotonic() - started + last + 120 > limit:
                    return
            rollout = collect(engine, arm, step, out=out, run_name=run_name, benchmark=benchmark,
                              seed_offset=seed_offset)
            options = {"benchmark": benchmark} if benchmark != stage_d.MUSIQUE else {}
            update, credit = optimize(engine, trainer, padding, arm, step, arm_results, rollout, critic, **options)
            target = arm_adapters / f"update_{step}"
            target.mkdir(parents=True, exist_ok=True)
            trainer[0].save_pretrained(target, safe_serialization=True)
            if critic is not None:
                head, history = critic
                torch.save({"head": head.state_dict(), "history": history}, target / "value.pt")
            if step < UPDATES:
                torch.save(trainer[1].state_dict(), target / "optimizer.pt")
            training_gpu_seconds = rollout["gpu_seconds"] + credit.get("gpu_seconds", 0) + update["gpu_seconds"]
            write_json(arm_results / f"update_{step}/summary.json", {
                "arm": run_name, "update": step, "training_gpu_seconds": training_gpu_seconds, "optimizer_step": update,
                "credit": credit, "rollout": source(arm_results / f"update_{step}/rollout.json")})
            print(f"{run_name} update {step}: {training_gpu_seconds:.1f} training GPU s.", flush=True)
            prior_export, export = export, qwen_serving_adapter(target)
            select_adapter(engine, export, step)
            if prior_export:
                rmtree(prior_export, ignore_errors=True)
            if step in evaluation_steps:
                evaluate_step(step)
            if step > 1:
                superseded = arm_adapters / f"update_{step - 1}"
                (superseded / "optimizer.pt").unlink(missing_ok=True)
    finally:
        engine.close()
        if export:
            rmtree(export, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "completed", "remaining"))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    if args.action == "completed":
        raise SystemExit(0 if completed(args.arm) else 1)
    if args.action == "remaining":
        print(remaining(args.arm))
    else:
        cell(args.arm)


if __name__ == "__main__":
    guarded(main)
