"""AT-GRPO action groups and selected-path credit for the Stage D relay."""

from collections import defaultdict
from dataclasses import replace

from .ours_a13_relay import is_answerer, run_batch
from .ours_a19_credit import grpo_advantages
from .ours_v3 import check_answer, compact
from .ours_v4 import VALUE_CARD, VALUE_PROMPTS
from .scoring import score_problem
from .tasks import stable_seed


def local_reward(request, item, text):
    text = text.strip()
    if is_answerer(request):
        answer = check_answer(text)
        final = request.text.endswith(VALUE_PROMPTS["final"])
        valid = answer is not None or (not final and text == "MORE")
        return 0.20 * valid + 0.80 * score_problem(answer, item)[0]
    value = VALUE_CARD.fullmatch(text)
    return 0.20 * (text == "NONE" or bool(value and value["value"].strip()))


class TreeSampler:
    def __init__(self, engine, items):
        self.engine = engine
        self.items = items
        self.groups = defaultdict(list)

    def generate(self, requests):
        choices = [candidate for request in requests for candidate in (
            request, *(replace(request, seed=stable_seed(request.seed, "AT-GRPO", i)) for i in range(1, 4)))]
        samples = iter(self.engine.generate(choices))
        selected = []
        for request in requests:
            calls = [next(samples) for _ in range(4)]
            distinct = len({call["text"] for call in calls})
            rewards = [local_reward(request, self.items[request.problem], call["text"]) for call in calls]
            winner = max(range(len(calls)), key=rewards.__getitem__)
            self.groups[request.episode].append({
                "locals": rewards, "selected": winner, "distinct_outputs": distinct,
                "alternatives": [{**compact(call), **{field: call[field] for field in
                    ("prompt_ids", "completion_ids", "sample_logprobs")}} for call in calls],
            })
            selected.append(calls[winner])
        return selected


def collect_batch(engine, indexed, width):
    sampler = TreeSampler(engine, {item.id: item for item, _, _ in indexed})
    rows = run_batch(sampler, indexed, width)
    for row in rows:
        row["atgrpo_groups"] = sampler.groups[row["episode"]]
    return rows


def actions(rows):
    result = []
    for row in rows:
        for group in row["atgrpo_groups"]:
            rewards = group["locals"].copy()
            rewards[group["selected"]] += row["em"]
            weights = grpo_advantages(rewards)
            result.extend((call, weight) for call, weight in zip(group["alternatives"], weights, strict=True)
                          if call["completion_ids"])
    return result
