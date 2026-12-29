"""Freeze the single-agent sample count from a paired development screen."""
import json

from .runtime import ROOT, write_json


def plan_path(model, dataset, provisional):
    stage = "smoke" if provisional else "pilot"
    return ROOT / "plan/token_match" / stage / model / f"{dataset}.json"


def freeze_token_match(model, dataset, single_path, swarm_path, *, provisional):
    single, swarm = (json.loads(path.read_text()) for path in (single_path, swarm_path))
    ids = [row["problem"] for row in single["episodes"]]
    assert ids == [row["problem"] for row in swarm["episodes"]]
    assert len(set(ids)) == len(ids) == (8 if provisional else 200)
    assert single["settings"]["arm"] == "I0" and swarm["settings"]["arm"] == "I5"
    assert single["inference_stack"] == swarm["inference_stack"]
    single_mean, swarm_mean = (row["summary"]["mean_episode_completion_tokens"] for row in (single, swarm))
    assert single_mean > 0
    plan = {"model": model, "dataset": dataset, "provisional": provisional, "problems": len(ids),
            "mean_i0_tokens": single_mean, "mean_i5_tokens": swarm_mean,
            "i0_completion_cap": single["settings"]["final_cap"],
            "samples": max(1, round(swarm_mean / single_mean)),
            "i0_source": str(single_path.relative_to(ROOT)), "i5_source": str(swarm_path.relative_to(ROOT))}
    write_json(plan_path(model, dataset, provisional), plan)
    return plan["samples"]
