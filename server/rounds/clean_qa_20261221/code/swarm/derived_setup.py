"""Build the derived board settings from measured development artifacts."""
from dataclasses import asdict
import json
from statistics import mean

from .derived_credit import BoardCosts, CreditFeatures, DerivedCalibration, keep_post
from .episodes import Settings
from .runtime import ROOT


def read(path):
    return json.loads(path.read_text())


def load_calibration_rows(credit_path, judge_path):
    source = read(credit_path)["posts"]
    judgment = read(judge_path)
    rows = {key: CreditFeatures(**row) if row is not None else None for key, row in judgment["features"].items()
            if key in source}
    return rows, {key: source[key]["c_sub"] for key in rows}


def board_costs(card, model, episode_seconds, context_tokens):
    params = model.get("nominal_active_parameters", model["parameters"])
    layers = model["kv_layers"]
    kappa = sum(row["bytes_per_token"] for row in layers
                if row["sliding_window"] is None or context_tokens < row["sliding_window"])
    return BoardCosts(2 * params / card["median_F"], kappa, card["median_B"], episode_seconds)


def round_weights(settings, features, token_counts, calibration, costs):
    values = {turn: {} for turn in range(1, settings.rounds + 1)}
    fit = calibration.model
    for key, count in token_counts.items():
        episode, round_text, _ = key.rsplit(":", 2)
        turn = int(round_text)
        row = features.get(key)
        cohort = values[turn]
        cohort.setdefault(episode, 0.0)
        if keep_post(row, fit, count, costs.threshold(settings, turn)):
            cohort[episode] += fit.bracket(row)
    return {turn: mean(cohorts.values()) if cohorts else 0.0 for turn, cohorts in values.items()}


def episode_measurements(directory, dataset, placement="a"):
    inference = read(directory / "qualified" / f"{dataset}_I5.json")
    settings = Settings(**inference["settings"])
    assert settings.placement == placement
    episodes = inference["episodes"]
    counts = {}
    contexts = []
    for episode in episodes:
        for call in episode["calls"]:
            if call["action"].startswith("post:"):
                _, turn, slot = call["action"].split(":")
                counts[f'{episode["episode"]}:{turn}:{slot}'] = call["completion_tokens"]
                contexts.append(call["prompt_tokens"])
    return settings, counts, inference["summary"]["gpu_seconds"] / len(episodes), mean(contexts)


def smoke_setup(model, dataset, variant):
    root = ROOT / "results/smoke"
    folder = root / "credit" / model
    observations, outcomes = load_calibration_rows(folder / "counterfactual.json",
                                                    folder / f"derived_judge_{model}.json")
    settings, lengths, elapsed, context = episode_measurements(root / "inference" / model, dataset)
    calibration = DerivedCalibration(variant=variant)
    calibration.observe(observations.values(), outcomes.values())
    calibration.refit()
    if calibration.model is None:
        raise ValueError("Smoke calibration has no parsable paired posts")
    speed = root / "speed"
    costs = board_costs(read(speed / "card_constants.json"), read(speed / model / "model_constants.json"),
                        elapsed, context)
    retained = read(folder / f"derived_judge_{model}.json")["retention_features"]
    retention = {key: CreditFeatures(**row) if row is not None else None for key, row in retained.items()}
    weights = round_weights(settings, retention, lengths, calibration, costs)
    return calibration, costs, weights


def setup_record(calibration, costs, round_weights):
    return {"fit": asdict(calibration.model), "board_costs": asdict(costs), "round_weights": round_weights}
