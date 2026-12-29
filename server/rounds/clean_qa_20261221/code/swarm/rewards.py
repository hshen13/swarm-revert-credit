"""Reward definitions and grouping used by the training arms."""
from collections import defaultdict
from statistics import mean

from .information import encoded_features
from .training import Action, advantages


def team_rewards(trajectory, final):
    return [Action(call, final, (call["problem"],)) for call in trajectory]


def episode_advantages(episodes, final_scores):
    rewards = [Action({}, final_scores[episode.key], (episode.task.id,)) for episode in episodes]
    return dict(zip((episode.key for episode in episodes), advantages(rewards), strict=True))


def parl_rewards(episode, final, fraction, parallel_weight=1.0, finish_weight=1.0):
    """Kimi PARL with local dispatch-width and completed-text counters."""
    widths = defaultdict(int)
    workers = []
    trainable = []
    for call in episode.calls:
        if call["action"].startswith("worker:"):
            _, wave, _ = call["action"].split(":")
            widths[wave] += 1
            workers.append(call)
        else:
            trainable.append(call)
    parallel = sum(widths.values()) / (episode.settings.agents * episode.settings.rounds)
    finish = mean(bool(c["text"].strip()) and c["finish"] == "stop" for c in workers) if workers else 0.0
    anneal = max(0.0, 1.0 - 2.0 * fraction)
    reward = final + anneal * (parallel_weight * parallel + finish_weight * finish)
    return [Action(call, reward, (call["problem"], call["action"])) for call in trainable]


def mappa_rewards(trajectory, grades):
    return [Action(call, grade, (call["problem"], call["action"]))
            for call, grade in zip(trajectory, grades, strict=True) if grade is not None]


def sharp_rewards(trajectory, final, masked):
    worker_credits = {worker: final - value for worker, value in masked.items()}
    positive = mean(max(0, credit) for credit in worker_credits.values()) if worker_credits else 0.0
    actions = []
    for call in trajectory:
        action = call["action"]
        if action.startswith("worker:"):
            worker = int(action.rsplit(":", 1)[-1])
            reward = worker_credits[worker]
        else:
            reward = final + positive
        actions.append(Action(call, reward, (call["problem"], action)))
    return actions


def maporl_rewards(trajectory, verifier_scores):
    turns = defaultdict(list)
    for call in trajectory:
        _, round_index, _ = call["action"].split(":")
        turn = int(round_index)
        turns[turn].append((call, verifier_scores[call["action"]]))
    actions = []
    for turn, rows in sorted(turns.items()):
        later = [grade for later_turn, future in turns.items() if later_turn > turn for _, grade in future]
        influence = mean(later) if later else 0.0
        actions.extend(Action(call, grade + influence, (call["problem"], call["action"])) for call, grade in rows)
    return actions


def lead_rewards(episodes, final_scores, labels, progress):
    episode_rewards = [Action({}, final_scores[e.key], (e.task.id,)) for e in episodes]
    weight = 0.4 - 0.2 * min(1.0, max(0.0, (progress - 0.1) / 0.6))
    actions = []
    for episode, team in zip(episodes, advantages(episode_rewards), strict=True):
        gated = {}
        for call in episode.calls:
            action = call["action"]
            if action.startswith("worker:"):
                label = labels.get((episode.key, action), "neutral")
                gated[action] = {"helpful": max(team, 0.0), "neutral": team,
                                 "harmful": min(team, 0.0)}[label]
        factor = weight / max(1, sum(value != 0.0 for value in gated.values()))
        for call in episode.calls:
            action = call["action"]
            value = gated[action] * factor if action in gated else team
            actions.append(Action(call, value, (episode.task.id,), direct_advantage=True))
    return actions


class Calibration:
    def __init__(self):
        self.model = None
        self.rows = []

    def fit(self, features, contributions):
        self.observe(features, contributions)
        self.refit()

    def observe(self, features, contributions):
        self.rows.extend((vector, value) for vector, value in zip(features, contributions, strict=True)
                         if vector is not None)

    def refit(self):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.rows:
            x, y = zip(*self.rows, strict=True)
            self.model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            self.model.fit(encoded_features(x), y)

    def predict(self, features):
        if features is None or self.model is None:
            return 0.0
        return float(self.model.predict(encoded_features([features]))[0])


def calibrated_rewards(episode, outcome_advantage, features, calibration, lambda_final=0.5, credit=True, aggregator_lambda=None):
    actions = []
    outcome = lambda_final * outcome_advantage
    for call in episode.calls:
        action = call["action"]
        if action.startswith("post:"):
            _, round_index, agent = action.split(":")
            value = features[(int(round_index), int(agent))]
            reward = calibration.predict(value) if credit else 0.0
            tokens = tuple(call["prompt_ids"])
            actions.append(Action(call, reward, (episode.task.id, int(round_index), tokens),
                                  (round_index, int(agent)), outcome_offset=outcome))
        elif action == "aggregate":
            value = outcome if aggregator_lambda is None else aggregator_lambda * outcome_advantage
            actions.append(Action(call, value, (episode.task.id,), direct_advantage=True))
    return actions
