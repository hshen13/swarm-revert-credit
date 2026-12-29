"""Counterfactual continuations and local-judge rubric features."""
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, replace
import json
from statistics import mean

from .engine import Request
from .episodes import Episode, body, board_text, run
from .runtime import ROOT
from .scoring import score_problem
from .tasks import Problem, stable_seed

RUBRICS = (*tuple(f"U{i}" for i in range(6)), "U6p", "U6r")
SELECTABLE_RUBRICS = ("U1", "U2", "U3", "U5", "U6p")


@dataclass(frozen=True)
class Post:
    problem: Problem | None
    episode: Episode
    round: int
    agent: int

    @property
    def key(self):
        return f"{self.episode.key}:{self.round}:{self.agent}"

    @property
    def previous(self):
        if self.round in self.episode.board_history:
            return self.episode.board_history[self.round]
        return [p for p in self.episode.posts if p[0] < self.round]

    @property
    def same_round(self):
        return [p for p in self.episode.posts if p[0] == self.round]

    @property
    def text(self):
        return next(text for _, agent, text in self.same_round if agent == self.agent)


@dataclass(frozen=True)
class RoundSubset:
    problem: Problem
    episode: Episode
    slots: Collection[int]


@dataclass(frozen=True)
class RoundReplay:
    problem: Problem
    episode: Episode
    current: tuple
    tokens: dict


def replay_round(engine, round_index, replays, seed, *, auxiliary=None, rubric_policy=None):
    if not replays:
        return []
    source_settings = replays[0].episode.settings
    if (source_settings.arm != "I5" or not 1 <= round_index <= source_settings.rounds
            or any(replay.episode.settings != source_settings for replay in replays)):
        raise ValueError("Round replays require one I5 round and shared source settings")
    settings = replace(source_settings, seed=stable_seed(seed, "cf", round_index))
    tasks, prefixes, grades, probabilities = [], [], [], []
    for replay in replays:
        episode = replay.episode
        if replay.problem.id != episode.task.id:
            raise ValueError("A replay problem must match its source episode")
        prior = episode.board_history.get(round_index, tuple(p for p in episode.posts if p[0] < round_index))
        tasks.append(replay.problem.policy_input())
        prefixes.append([*prior, *replay.current])
        grades.append({p[:2]: episode.board_grades[p[:2]] for p in prior if p[:2] in episode.board_grades})
        probabilities.append({r: p for r, p in episode.board_probabilities.items() if r < round_index})
    return run(engine, tasks, settings, board_prefixes=(round_index, prefixes), auxiliary=auxiliary,
               rubric_policy=rubric_policy, board_prefix_scores=grades,
               board_prefix_tokens=[replay.tokens for replay in replays], board_prefix_probabilities=probabilities)


def continue_round_subsets(engine, round_index, subsets, seed, *, rubric_policy=None):
    """Batch replays from arbitrary subsets of a round, preserving original slot order."""
    replays = []
    for subset in subsets:
        slots = set(subset.slots)
        current = {p[1]: p for p in subset.episode.posts if p[0] == round_index}
        if not current or not slots <= current.keys():
            raise ValueError(f"Round {round_index} has no requested source posts for {subset.episode.key}")
        ordered = tuple(current[slot] for slot in sorted(slots))
        current_keys = {p[:2] for p in ordered}
        tokens = {key: n for key, n in subset.episode.post_tokens.items() if key in current_keys}
        replays.append(RoundReplay(subset.problem, subset.episode, ordered, tokens))
    return replay_round(engine, round_index, replays, seed, rubric_policy=rubric_policy)


def continuation_row(post, answer, calls, repeat):
    exact, _ = score_problem(answer, post.problem)
    wall_seconds = max(c["end"] for c in calls) - min(c["start"] for c in calls) if calls else 0.0
    return {
        "repeat": repeat, "success": exact, "answer": answer, "answer_parsable": answer is not None,
        "reused_episode": not calls, "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "cached_prompt_tokens": sum(c["cached_prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "wall_seconds": wall_seconds, "gpu_seconds": wall_seconds, "calls": calls,
    }


def counterfactuals(engine, posts, repeats, seed, auxiliary=None, rubric_policy=None, keep_only=False,
                    include_removal=True, reuse_episode=False):
    branches = ("with",) if keep_only else ("with", "without", "substitute") if include_removal else ("with", "substitute")
    by_round = defaultdict(list)
    for post in posts:
        by_round[post.round].append(post)
    outcomes = {}
    for round_index, group in sorted(by_round.items()):
        settings = group[0].episode.settings
        assert settings.arm == "I5"
        assert all(post.episode.settings == settings for post in group)
        originals = []
        for post in () if keep_only else group:
            original = next(c for c in post.episode.calls if c["action"] == f"post:{post.round}:{post.agent}")
            originals.extend(Request(
                post.episode.task.id, post.episode.key, f"substitute:{post.round}:{post.agent}:{repeat}", "",
                stable_seed(seed, post.key, repeat, "substitute"), original["cap"], original["thinking"],
                original["adapter"], temperature=original["temperature"], input_ids=original["prompt_ids"],
            ) for repeat in range(repeats))
        replacements = iter(engine.generate(originals, sequential=settings.engine == "E0"))
        replays, destinations = [], []
        for post in group:
            results = outcomes.setdefault(post.key, {name: [] for name in branches})
            for branch in branches:
                for repeat in range(repeats):
                    if reuse_episode and branch == "with" and repeat == 0:
                        results[branch].append(continuation_row(post, post.episode.answer, [], repeat))
                        continue
                    replacement = next(replacements) if branch == "substitute" else None
                    if replacement is not None:
                        current = [(r, agent, replacement["text"] if agent == post.agent else text)
                                   for r, agent, text in post.same_round]
                    else:
                        current = [p for p in post.same_round if branch == "with" or p[1] != post.agent]
                    tokens = {p[:2]: post.episode.post_tokens[p[:2]] for p in current
                              if p[:2] in post.episode.post_tokens}
                    if replacement is not None:
                        tokens[post.round, post.agent] = replacement["completion_tokens"]
                    replays.append(RoundReplay(post.problem, post.episode, tuple(current), tokens))
                    destinations.append((post, branch, repeat, replacement))
        continuations = replay_round(engine, round_index, replays, seed, auxiliary=auxiliary, rubric_policy=rubric_policy)
        auxiliary = None
        for (post, branch, repeat, replacement), episode in zip(destinations, continuations, strict=True):
            calls = episode.calls if replacement is None else [replacement, *episode.calls]
            outcomes[post.key][branch].append(continuation_row(post, episode.answer, calls, repeat))
    for value in () if keep_only else outcomes.values():
        keep = mean(row["success"] for row in value["with"])
        value["c_sub"] = keep - mean(row["success"] for row in value["substitute"])
        if include_removal:
            value["c_rem"] = keep - mean(row["success"] for row in value["without"])
        value["contribution"] = value["c_sub"]
    return outcomes


def json_response(text):
    clean = text.strip()
    if clean.startswith("\x60\x60\x60") and clean.endswith("\x60\x60\x60"):
        _, _, clean = clean.partition("\n")
        clean = clean[:-3].strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None


def checklist_valid(value):
    return isinstance(value, list) and len(value) == 6 and all(
        isinstance(x, str) and x.strip() for x in value
    )


def rubric_values(rubric, text, labels=()):
    value = json_response(text)
    if rubric == "U1":
        if isinstance(value, dict) and value.keys() == {"score"}:
            value = value["score"]
        return (value,) if type(value) is int and 0 <= value <= 10 else None
    if rubric == "U2" and type(value) is bool:
        return (int(value),)
    if rubric in ("U3", "U4") and isinstance(value, list) and len(value) == 6 and all(
        type(x) is bool for x in value
    ):
        return tuple(int(x) for x in value)
    if rubric == "U5" and isinstance(value, list) and all(type(x) is int for x in value):
        if len(value) == len(labels) and set(value) == set(labels):
            return tuple(value)
    if rubric in ("U6r", "U6p") and isinstance(value, list):
        keys = ("correct", "new", "used")
        if all(isinstance(claim, dict) and isinstance(claim.get("claim"), str)
               and claim["claim"].strip() and all(type(claim.get(k)) is bool for k in keys)
               for claim in value):
            counts = tuple(sum(claim[key] for claim in value) for key in keys)
            useful = sum(all(claim[key] for key in keys) for claim in value)
            return (len(value), *counts, useful)
    return None


def judge_request(post, action, text, seed, cap, adapter=False):
    return Request(post.episode.task.id, post.episode.key, action, text,
                   stable_seed(seed, post.key, action, "judge"), cap, adapter=adapter, temperature=0.0)


def judge_posts(engine, posts, seed, roots=None, dispatch=None, runtime=False, shared_first=False):
    wording = json.loads((ROOT / "plan/rubrics/draft.json").read_text())
    calls, requests = [], {}
    features = {post.key: {} for post in posts}
    requested = RUBRICS if roots is None else roots
    checklists = {}
    if "U4" in requested:
        assert not runtime and all(post.problem is not None for post in posts)
        by_problem = {post.problem.id: post for post in posts}
        refs = []
        for post in by_problem.values():
            reference = post.problem.judge_reference()
            if reference is None:
                continue
            text = f"{wording['U4_design']}\n\n{body(post.episode.task)}\nReference:\n{reference}"
            refs.append(judge_request(post, "U4_design", text, seed, 384))
        extracted = engine.generate(refs, temperature=0.0)
        calls.extend(extracted)
        for row in extracted:
            value = json_response(row["text"])
            row["rubric"] = "U4"
            row["parsable"] = checklist_valid(value)
            if checklist_valid(value):
                checklists[row["problem"]] = value

    for post in posts:
        if "U0" in requested:
            call = next(c for c in post.episode.calls if c["action"] == f"post:{post.round}:{post.agent}")
            features[post.key]["U0"] = (call["completion_tokens"],)
        for rubric in requested:
            if rubric == "U0":
                continue
            # All grades use the same task and prior board for this post.
            task = body(post.episode.task)
            if rubric == "U4":
                if post.problem.id not in checklists:
                    features[post.key][rubric] = None
                    continue
                task += "\nChecklist:\n" + json.dumps(checklists[post.problem.id], ensure_ascii=False)
            prior = board_text(post.previous)
            if shared_first:
                text = f"{task}\nBoard:{prior}\n{wording[rubric]}\n"
            else:
                text = f"{wording[rubric]}\n\n{task}\nBoard:{prior}\n"
            label = f"{rubric}:{post.round}:{post.agent}"
            labels = ()
            if rubric == "U5":
                label = f"{rubric}:{post.round}"
                labels = tuple(agent + 1 for _, agent, _ in post.same_round)
                text += "\nPosts to rank:" + board_text(post.same_round)
            else:
                text += f"\nPost by agent {post.agent + 1}:\n{post.text}\n"
            if rubric == "U6r":
                assert not runtime, "Retrospective U6 requires future posts"
                later = [p for p in post.episode.posts if p[0] > post.round]
                final = post.episode.calls[-1]["text"]
                text += f"\nLater board:{board_text(later)}\nFinal response:\n{final}\n"
            if runtime:
                label = f"runtime:{label}"
            key = (post.episode.key, label)
            if key not in requests:
                cap = 512 if rubric in ("U6r", "U6p") else 64
                request = judge_request(post, label, text, seed, cap, adapter=runtime)
                requests[key] = (request, rubric, labels, [])
            requests[key][3].append(post)

    pending = [request for request, _, _, _ in requests.values()]
    rows = dispatch(pending) if dispatch else engine.generate(pending)
    for (_, rubric, labels, subjects), row in zip(requests.values(), rows, strict=True):
        value = rubric_values(rubric, row["text"], labels)
        row["rubric"] = rubric
        row["parsable"] = value is not None
        calls.append(row)
        for post in subjects:
            features[post.key][rubric] = (value.index(post.agent + 1) + 1,) if rubric == "U5" and value else value
    return features, calls
