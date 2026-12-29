"""Shared-prefix judge requests for the fixed claim and board rubric."""
from dataclasses import asdict, dataclass
import json
from math import isfinite

from .credit import json_response
from .derived_credit import CreditFeatures
from .engine import Request
from .episodes import body, board_text
from .runtime import ROOT
from .tasks import stable_seed

WORDING = json.loads((ROOT / "plan/rubrics/derived.json").read_text())
CLAIM_KEYS = ("correct", "new", "needed")


def parse_judgment(kind, text, slots=(), inventory_size=0):
    value = json_response(text)
    if kind == "probability":
        if type(value) in (int, float) and isfinite(value) and 0 <= value <= 1:
            tenth = round(value * 10)
            if abs(value * 10 - tenth) < 1e-8:
                return tenth / 10
    elif kind == "overall":
        if type(value) is int and 0 <= value <= 10:
            return value
    elif kind == "inventory":
        if isinstance(value, list) and value and all(isinstance(x, str) and x.strip() for x in value):
            return value
    elif isinstance(value, dict) and set(value) == {str(slot + 1) for slot in slots}:
        if all(isinstance(claims, list) and all(
            isinstance(claim, dict) and isinstance(claim.get("claim"), str) and claim["claim"].strip()
            and all(type(claim.get(key)) is bool for key in (*CLAIM_KEYS, "repeated"))
            and isinstance(claim.get("inventory_ids"), list)
            and all(type(i) is int and 1 <= i <= inventory_size for i in claim["inventory_ids"])
            for claim in claims
        ) for claims in value.values()):
            return value
    return None


@dataclass(frozen=True)
class Judgments:
    features: dict
    retained_features: dict
    calls: list
    targets: list


@dataclass(frozen=True)
class JudgeRequest:
    problem: str
    episode: str
    label: str
    kind: str
    prefix: str
    suffix: str
    cap: int
    reference: str | None = None
    inventory: tuple = ()
    slots: tuple = ()

    @property
    def online_prompt(self):
        return self.prefix + self.suffix

    def request(self, seed, runtime):
        label = f"runtime:derived:{self.label}" if runtime else f"derived:{self.label}"
        reference = f"Reference for judging:\n{self.reference}\n" if self.reference else ""
        inventory = ""
        if self.inventory:
            inventory = "\nNeeded-claim inventory:\n" + "\n".join(
                f"{i}: {claim}" for i, claim in enumerate(self.inventory, 1)) + "\n"
        return Request(self.problem, self.episode, label, self.prefix + reference + inventory + self.suffix,
                       stable_seed(seed, self.episode, label, "judge"), self.cap, adapter=runtime, temperature=0.0)


def run_judge(engine, prompts, seed, runtime=False, target_engine=None, dispatch=None):
    assert not (runtime and target_engine is not None)
    requests = [prompt.request(seed, runtime) for prompt in prompts]
    assert len({request.seed for request in requests}) == len(requests)
    rows = dispatch(requests) if dispatch is not None else engine.generate(requests)
    values, targets = [], []
    for prompt, request, row in zip(prompts, requests, rows, strict=True):
        value = parse_judgment(prompt.kind, row["text"], prompt.slots, len(prompt.inventory))
        row.update(judge_kind=prompt.kind, parsable=value is not None, judgment=value)
        values.append(value)
        if target_engine is not None and value is not None:
            # The student prompt has exactly the live input fields even when the teacher sees a reference.
            ids = target_engine.input_ids(Request(request.problem, request.episode, request.action,
                                                  prompt.online_prompt, request.seed, request.cap))
            completion = row["completion_ids"]
            if engine is not target_engine:
                completion = target_engine.tokenizer.encode(row["text"], add_special_tokens=False)
                if row["finish"] == "stop" and target_engine.stops:
                    completion.append(target_engine.stops[0])
            targets.append({**row, "prompt_ids": ids, "prompt_tokens": len(ids),
                            "completion_ids": completion, "completion_tokens": len(completion)})
    return values, rows, targets


def judge_boards(engine, boards, seed, *, runtime=False, target_engine=None):
    prompts = [JudgeRequest(episode.task.id, episode.key, f"probability:{turn}", "probability",
                            body(episode.task) + "\nRetained board:" + board_text(board),
                            f"\n{WORDING['probability']}\n", 16)
               for episode, turn, board in boards]
    values, calls, targets = run_judge(engine, prompts, seed, runtime, target_engine)
    return {(episode.key, turn): p for (episode, turn, _), p in zip(boards, values, strict=True)}, calls, targets


def judge_inventory(engine, problems, seed):
    assert all(problem.split == "dev" for problem in problems)
    prompts = [JudgeRequest(problem.id, problem.id, "inventory", "inventory",
                            body(problem.policy_input()) + f"\n{WORDING['inventory']}\n", "", 1024,
                            reference=problem.judge_reference())
               for problem in problems]
    values, calls, _ = run_judge(engine, prompts, seed)
    return {problem.id: value for problem, value in zip(problems, values, strict=True)}, calls


def judge_rounds(engine, rounds, posts, probabilities, seed, *, runtime=False, overall=False,
                 references=False, inventory=None, target_engine=None, dispatch=None):
    """Grade each round's candidates in one call, optionally add the U1 reference."""
    assert not (runtime and (references or inventory is not None))
    subjects = {(post.episode.key, post.round, post.agent): post for post in posts}
    by_round = {(post.episode.key, post.round): post for post in posts}
    pending = []
    for episode, turn in rounds:
        prior = episode.board_history.get(turn, tuple(p for p in episode.posts if p[0] < turn))
        current = sorted((p for p in episode.posts if p[0] == turn), key=lambda p: p[1])
        prefix = body(episode.task) + "\nPrior board:" + board_text(prior)
        subject = by_round.get((episode.key, turn))
        reference = subject.problem.judge_reference() if references and subject is not None else None
        if current and overall != "only":
            slots = tuple(slot for _, slot, _ in current)
            known = tuple(inventory.get(episode.task.id) or ()) if inventory else ()
            pending.append((episode.key, turn, None, JudgeRequest(
                episode.task.id, episode.key, f"claims:{turn}", "claims", prefix + f"\n{WORDING['claims']}\n",
                "\nCandidate posts:" + board_text(current), min(8192, 256 + 512 * len(slots)),
                reference=reference, inventory=known, slots=slots,
            )))
        if overall:
            for _, slot, text in current:
                if (episode.key, turn, slot) in subjects:
                    pending.append((episode.key, turn, slot, JudgeRequest(
                        episode.task.id, episode.key, f"overall:{turn}:{slot}", "overall",
                        prefix + f"\n{WORDING['overall']}\n", f"\nCandidate post:\n{text}\n", 16,
                    )))

    values, calls, targets = run_judge(engine, [entry[-1] for entry in pending], seed, runtime, target_engine, dispatch)
    by_key = {entry[:3]: value for entry, value in zip(pending, values, strict=True)}
    features, retained = {}, {}
    for post in posts:
        key = post.episode.key, post.round
        p_hat = probabilities.get((post.episode.key, post.round - 1))
        claims_for_round = by_key.get((*key, None))
        score = by_key.get((*key, post.agent))
        features[post.key] = retained[post.key] = None
        if p_hat is None or (score is None if overall == "only" else claims_for_round is None):
            continue
        claims = claims_for_round[str(post.agent + 1)] if claims_for_round else []
        useful = [claim for claim in claims if all(claim[k] for k in CLAIM_KEYS)]
        n_minus = sum(not claim["correct"] for claim in claims)
        remaining = post.episode.settings.rounds - post.round
        features[post.key] = CreditFeatures(p_hat, len(useful), n_minus, remaining, score)
        retained[post.key] = CreditFeatures(p_hat, sum(not c["repeated"] for c in useful), n_minus, remaining, score)
    return Judgments(features, retained, calls, targets)


def candidate_rounds(posts):
    return list({(p.episode.key, p.round): (p.episode, p.round) for p in posts}.values())


def observed_boards(rounds, episodes=None):
    boards = {}
    for episode, turn in rounds:
        key = episode.key, turn - 1
        board = episode.board_history.get(turn, tuple(p for p in episode.posts if p[0] < turn))
        boards[key] = (episode, turn - 1, board)
    # The last retained board is also used by the live judge.
    for episode in episodes or ():
        turn = max(r for r, _, _ in episode.posts)
        board = episode.kept_posts if episode.board_history else episode.posts
        boards[episode.key, turn] = (episode, turn, board)
    return list(boards.values())


def serialize_features(features):
    return {key: asdict(row) if row is not None else None for key, row in features.items()}
