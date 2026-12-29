"""Round-synchronous inference arms and append-only board prompts."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re

from .engine import Request
from .runtime import SEED, SYSTEM
from .scoring import canonical, parse
from .tasks import TaskInput, stable_seed


@dataclass(frozen=True)
class Settings:
    arm: str
    agents: int = 4
    rounds: int = 3
    post_cap: int = 128
    final_cap: int = 512
    think_cap: int | None = None
    placement: str = "a"
    engine: str = "E3"
    seed: int = SEED
    vote_samples: int | None = None
    role_suffix: bool = False


@dataclass
class Episode:
    task: TaskInput
    ordinal: int
    settings: Settings
    calls: list[dict] = field(default_factory=list)
    posts: list[tuple[int, int, str]] = field(default_factory=list)
    answer: str | None = None
    tied_answers: tuple[str, ...] = ()
    share_answers: tuple[str | None, ...] = ()
    vote_distinct: int | None = None
    kept_posts: list[tuple[int, int, str]] = field(default_factory=list)
    board_history: dict[int, tuple] = field(default_factory=dict)
    board_grades: dict[tuple[int, int], float] = field(default_factory=dict)
    post_tokens: dict[tuple[int, int], int] = field(default_factory=dict)
    board_probabilities: dict[int, float | None] = field(default_factory=dict)
    stopped_round: int | None = None

    @property
    def key(self):
        return f"{self.task.id}:{self.ordinal}"

    def request(self, action, text, cap, thinking=False, adapter=True, system=None):
        return Request(self.task.id, self.key, action, text,
                       stable_seed(self.settings.seed, self.key, action), cap, thinking, adapter, system)


def body(task, all_evidence=False):
    text = f"Problem:\n{task.question}\n"
    if all_evidence and task.evidence:
        text += "\nEvidence:\n" + "\n\n".join(task.evidence) + "\n"
    return text


def final_instruction(task):
    if task == "T5":
        return ("Give a brief explanation citing evidence docids in square brackets, followed by "
                "one line 'Exact Answer: <answer>' and one line 'Confidence: <0–100>%'.")
    if task == "T4":
        return "Return the complete Python program in one fenced Python code block."
    form = r" Use \boxed{...} for the mathematical answer." if task == "T2" else ""
    return 'Give your final answer on a single line using the format "Answer: <your answer>".' + form


def board_text(posts, grades=None):
    grades = grades or {}
    lines = []
    for round_index, agent, text in posts:
        grade = grades.get((round_index, agent))
        suffix = f" (score {grade:.6g})" if grade is not None else ""
        lines.append(f"\nRound {round_index}, agent {agent + 1}{suffix}:\n{text}\n")
    return "".join(lines)


ROLES = (
    "Find useful facts or intermediate steps.",
    "Connect facts or steps into an explanation.",
    "Check the reasoning and flag errors or gaps.",
    "Develop a competing approach or resolve an outstanding question.",
)


def agent_prompt(episode, hands, round_index, agent):
    settings = episode.settings
    posts = episode.board_history.get(round_index, episode.posts)
    if settings.arm == "I2":
        own = [post for post in posts if post[1] == agent]
        others = [post for post in posts if post[1] != agent]
        evidence = hands[agent] if round_index == 1 or settings.placement == "a" else ""
        return (f"You are debater {agent + 1}. Give your own proposed answer with concise reasoning.\n"
                f"Your earlier responses:{board_text(own)}\nYour evidence:\n{evidence}\n"
                f"{body(episode.task)}\nOther debaters' previous responses:{board_text(others)}\n"
                f"{final_instruction(episode.task.task)}")
    if settings.arm == "I5-nc":
        posts = [post for post in posts if post[1] == agent]
    shared = body(episode.task) + "\nBoard:" + board_text(posts)
    private = f"\nWrite one concise post for round {round_index}.\n"
    if episode.task.task == "T4":
        private += "Share a plan, a code fragment, a test idea, or a bug report that advances the program.\n"
    if settings.role_suffix:
        private += f"You are agent {agent + 1}. {ROLES[agent % len(ROLES)]}\n"
    if hands[agent] and (round_index == 1 or settings.placement == "a"):
        private += f"\nYour evidence:\n{hands[agent]}\n"
    if settings.engine in ("E0", "E1", "E2"):
        return private.lstrip() + "\n" + shared
    return shared + private


def aggregate_prompt(episode):
    posts = episode.kept_posts if episode.board_history else episode.posts
    return (body(episode.task) + "\nBoard:" + board_text(posts, episode.board_grades)
            + "\n" + final_instruction(episode.task.task))


def post_system(episode, rubric_policy=None):
    settings = episode.settings
    if settings.arm not in ("I5", "I5-nc"):
        return None
    system = f"{SYSTEM} Keep each board post to about {round(settings.post_cap * 0.6)} words or fewer."
    if episode.task.task == "T2":
        system += " Make one contribution per post: one step, one intermediate result, or one check of an earlier post."
    if rubric_policy is not None:
        system += "\n" + rubric_policy.guidance
    return system


def vote_ties(texts, task):
    votes = {}
    counts = Counter()
    for text in texts:
        answer = parse(text, task)
        if answer is not None:
            key = canonical(answer, task)
            votes.setdefault(key, answer)
            counts[key] += 1
    highest = max(counts.values(), default=0)
    return tuple(votes[key] for key, count in counts.items() if count == highest)


def vote(texts, task):
    ties = vote_ties(texts, task)
    # Single-agent votes break ties by the first sampled answer.
    return ties[0] if ties else None


def generate(backend, entries, settings, temperature, auxiliary=None):
    requests = [request for _, request in entries]
    if auxiliary is not None:
        extra, _ = auxiliary
        requests.extend(extra)
    assert len({request.seed for request in requests}) == len(requests)
    rows = backend.generate(requests, sequential=settings.engine == "E0", temperature=temperature)
    if auxiliary is not None:
        destination = auxiliary[1]
        destination.extend(rows[len(entries):])
        rows = rows[:len(entries)]
    for (episode, _), row in zip(entries, rows, strict=True):
        episode.calls.append(row)
    return rows


def run(backend, tasks, settings, temperature=0.7, samples=1, board_prefixes=None, frozen_workers=False,
        auxiliary=None, rubric_policy=None, board_prefix_scores=None, board_prefix_tokens=None, board_prefix_probabilities=None):
    if settings.agents <= 0 or settings.rounds <= 0:
        raise ValueError("The swarm needs at least one agent and one round")
    assert all(isinstance(task, TaskInput) for task in tasks)
    ordinals = Counter()
    episodes = []
    for task in tasks:
        for _ in range(samples):
            episodes.append(Episode(task, ordinals[task.id], settings))
            ordinals[task.id] += 1
    if settings.arm == "I0-share":
        assert all(episode.task.task == "T1" for episode in episodes)
        entries = [
            (episode, episode.request(f"share:{seat}", body(episode.task) + f"\nEvidence:\n{evidence}\n"
                                      + final_instruction(episode.task.task), settings.final_cap))
            for episode in episodes for seat, evidence in enumerate(episode.task.policy_evidence(settings.agents))
        ]
        generate(backend, entries, settings, temperature)
        for episode in episodes:
            episode.share_answers = tuple(parse(row["text"], episode.task.task) for row in episode.calls)
        return episodes
    if settings.arm in ("I0", "I0-think", "I0-think-long", "I1", "I1-tok"):
        call_count = 1
        if settings.arm == "I1":
            call_count = settings.agents * settings.rounds + 1
        elif settings.arm == "I1-tok":
            call_count = settings.vote_samples
            if call_count is None or call_count < 1:
                raise ValueError("I1-tok requires a positive fixed sample count")
        thinking = settings.arm in ("I0-think", "I0-think-long")
        cap = {"I0-think": settings.think_cap, "I0-think-long": 8192}.get(settings.arm, settings.final_cap)
        if cap is None:
            raise ValueError("I0-think requires a measured swarm completion budget")
        entries = [
            (e, e.request(f"sample:{i}", body(e.task, all_evidence=True) + "\n" + final_instruction(e.task.task),
                          cap, thinking))
            for e in episodes for i in range(call_count)
        ]
        generate(backend, entries, settings, temperature)
        for e in episodes:
            e.vote_distinct = len({tuple(row["completion_ids"]) for row in e.calls})
            e.answer = vote([row["text"] for row in e.calls], e.task.task)
        return episodes
    if settings.arm == "I3":
        return orchestrate(backend, episodes, settings, temperature, frozen_workers)
    if settings.arm == "I4":
        return pipeline(backend, episodes, settings, temperature)
    if settings.arm not in ("I2", "I5", "I5-nc"):
        raise ValueError(f"Unsupported structure {settings.arm}")
    if rubric_policy is not None and settings.arm != "I5":
        raise ValueError("Rubric synchronization requires I5")

    hands = [e.task.policy_evidence(settings.agents) for e in episodes]
    first_round = 1
    if board_prefixes is not None:
        # A counterfactual branch must pass its original round explicitly
        # because removing its only post can empty that round.
        after_round, prefixes = board_prefixes
        first_round = after_round + 1
        for episode, posts in zip(episodes, prefixes, strict=True):
            episode.posts.extend(posts)
        if board_prefix_tokens is not None:
            for episode, tokens in zip(episodes, board_prefix_tokens, strict=True):
                episode.post_tokens.update(tokens)
        if episodes and rubric_policy is not None and rubric_policy.filters:
            for episode, grades in zip(episodes, board_prefix_scores, strict=True):
                episode.kept_posts.extend(post for post in episode.posts if post[0] < after_round)
                episode.board_grades.update(grades)
                episode.board_history[after_round] = tuple(episode.kept_posts)
            if board_prefix_probabilities is not None:
                for episode, p in zip(episodes, board_prefix_probabilities, strict=True):
                    episode.board_probabilities.update(p)
            rubric_policy.setup(backend, episodes, after_round - 1)
            rubric_policy.score_round(backend, episodes, after_round)
    elif episodes and rubric_policy is not None and rubric_policy.filters:
        rubric_policy.setup(backend, episodes, 0)
    for round_index in range(first_round, settings.rounds + 1):
        active = [(episode, hand) for episode, hand in zip(episodes, hands, strict=True)
                  if episode.stopped_round is None]
        if not active:
            break
        if rubric_policy is not None and rubric_policy.filters:
            for episode, _ in active:
                episode.board_history[round_index] = tuple(episode.kept_posts)

        entries = [
            (e, e.request(f"post:{round_index}:{agent}", agent_prompt(e, hand, round_index, agent),
                          settings.post_cap, system=post_system(e, rubric_policy)))
            for e, hand in active
            for agent in range(settings.agents)
        ]
        rows = generate(backend, entries, settings, temperature, auxiliary=auxiliary)
        auxiliary = None
        for (episode, request), row in zip(entries, rows, strict=True):
            agent = int(request.action.rsplit(":", 1)[1])
            episode.posts.append((round_index, agent, row["text"]))
            episode.post_tokens[round_index, agent] = row["completion_tokens"]
        if rubric_policy is not None and rubric_policy.filters:
            rubric_policy.score_round(backend, [episode for episode, _ in active], round_index)
    if settings.arm == "I2":
        for episode in episodes:
            final_calls = [call for call in episode.calls if call["action"].startswith(f"post:{settings.rounds}:")]
            episode.vote_distinct = len({tuple(row["completion_ids"]) for row in final_calls})
            episode.tied_answers = vote_ties(
                [text for round_index, _, text in episode.posts if round_index == settings.rounds],
                episode.task.task,
            )
            episode.answer = next(iter(episode.tied_answers), None)
        return episodes
    entries = [(e, e.request("aggregate", aggregate_prompt(e), settings.final_cap)) for e in episodes]
    rows = generate(backend, entries, settings, temperature, auxiliary=auxiliary)
    for episode, row in zip(episodes, rows, strict=True):
        episode.answer = parse(row["text"], episode.task.task)
    return episodes


def orchestrate(backend, episodes, settings, temperature, frozen_workers):
    hands = [e.task.policy_evidence(settings.agents) for e in episodes]
    for wave in range(1, settings.rounds + 1):
        plans = [
            (e, e.request(f"plan:{wave}",
                          f"You coordinate up to {settings.agents} workers. Assign independent tasks "
                          "in parallel. For each selected worker, write one line 'Worker N: task'. "
                          "If the existing findings suffice, write 'Ready'.\n"
                          f"Prior findings:{board_text(e.posts)}\n{body(e.task)}",
                          settings.post_cap))
            for e in episodes
        ]
        rows = generate(backend, plans, settings, temperature)
        dispatch = []
        for episode, evidence, row in zip(episodes, hands, rows, strict=True):
            assignments = {}
            for label, task in re.findall(r"(?im)^[ \t]*Worker (\d+):[ \t]*(.+)$", row["text"]):
                seat = int(label) - 1
                if 0 <= seat < settings.agents:
                    assignments.setdefault(seat, task)
            for seat, task in assignments.items():
                hand = evidence[seat] if wave == 1 or settings.placement == "a" else ""
                text = (f"You are worker {seat + 1}. Complete the assigned task and send your findings.\n"
                        f"Assignment: {task}\nYour evidence:\n{hand}\n{body(episode.task)}")
                dispatch.append((episode, episode.request(f"worker:{wave}:{seat}", text, settings.post_cap,
                                                         adapter=not frozen_workers)))
        results = generate(backend, dispatch, settings, temperature)
        for (episode, request), row in zip(dispatch, results or (), strict=True):
            seat = int(request.action.rsplit(":", 1)[1])
            episode.posts.append((wave, seat, row["text"]))
    entries = [
        (e, e.request("planner:final", "You are the orchestrator. Give the final response after using the worker findings.\n"
                      + board_text(e.posts) + "\n" + body(e.task) + "\n" + final_instruction(e.task.task),
                      settings.final_cap))
        for e in episodes
    ]
    rows = generate(backend, entries, settings, temperature)
    for episode, row in zip(episodes, rows, strict=True):
        episode.answer = parse(row["text"], episode.task.task)
    return episodes


def pipeline(backend, episodes, settings, temperature):
    # The middle role checks computations and evidence in prose.
    roles = (
        "You are the solver. Draft a concise solution to the problem.",
        "You are the checker. Verify the draft's computations and evidence, and correct any errors in prose.",
        "You are the verifier. Use the upstream messages to deliver the final answer.",
    )
    hands = [e.task.policy_evidence(len(roles)) for e in episodes]
    for seat, role in enumerate(roles):
        cap = settings.final_cap if seat == len(roles) - 1 else settings.post_cap
        entries = []
        for episode, hand in zip(episodes, hands, strict=True):
            text = (f"{role}\nUpstream messages:{board_text(episode.posts)}\n"
                    f"Your evidence:\n{hand[seat]}\n{body(episode.task)}")
            if seat == len(roles) - 1:
                text += "\n" + final_instruction(episode.task.task)
            entries.append((episode, episode.request(f"pipeline:{seat}", text, cap)))
        rows = generate(backend, entries, settings, temperature)
        for episode, row in zip(episodes, rows, strict=True):
            episode.posts.append((seat + 1, seat, row["text"]))
    for episode in episodes:
        episode.answer = parse(episode.calls[-1]["text"], episode.task.task)
    return episodes


def distinct_outputs(episodes):
    # Compare outputs at a fixed action across repeats, and individual
    # single-agent samples within the vote.
    sets = defaultdict(set)
    by_problem = defaultdict(set)
    for episode in episodes:
        for call in episode.calls:
            action = "sample" if call["action"].startswith("sample:") else call["action"]
            output = tuple(call["completion_ids"])
            sets[(episode.task.id, action)].add(output)
            by_problem[episode.task.id].add(output)
    result = defaultdict(dict)
    for (problem, action), outputs in sets.items():
        result[problem][action] = len(outputs)
    for problem, outputs in by_problem.items():
        result[problem]["all"] = len(outputs)
    return dict(result)
