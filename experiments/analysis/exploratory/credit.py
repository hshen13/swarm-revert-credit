"""CPU reference for whiteboard credit, Python 3.10+ and the standard library.

The inputs are recorded reader calls, accepted cards, parsed answers and a frozen
teacher-forcing callback. The reference does not sample, regenerate survivors,
fit a model or select hints. Supply training aliases only when assigning credit.
No aliases are passed to the router. Evaluation EM does not require board support.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import exp, fsum, isfinite
import re
import string


@dataclass(frozen=True)
class Card:
    wave: int                 # 0 for a pre-existing card, 1 onward for new posts
    reader: int
    value: str
    triggers: tuple[str, ...] = ()  # literal values recorded at the time of writing
    title: str = ""
    sentence: str = ""


Board = tuple[Card, ...]


@dataclass(frozen=True)
class Trace:
    question: str
    board: Board              # final board in its original order
    posts: tuple[int | None, ...]  # one board index per reader call, None if unposted
    answer: str | None        # parsed answer, None on parse failure
    stop_wave: int            # final answer request, held fixed for every edit
    answer_calls: int = 1     # earlier MORE calls followed by one final call

    def __post_init__(self):
        posted = [index for index in self.posts if index is not None]
        if sorted(posted) != [i for i, card in enumerate(self.board) if card.wave != 0]:
            raise ValueError("Every new card needs exactly one reader call. Exclude initial cards.")
        if self.answer_calls < 1 or self.stop_wave < 1:
            raise ValueError("Supply the recorded final answer call.")


@dataclass(frozen=True)
class Scores:
    ungated: float
    gated: float


@dataclass(frozen=True)
class Credit:
    factual: Scores
    readers: tuple[float, ...]    # aligned with Trace.posts
    answerer: tuple[float, ...]   # aligned with the answer calls in time order


def normalize(text: str) -> str:
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", clean).split())


def reader_triggers(board: Board, wave: int, reader: int, evidence) -> tuple[str, ...]:
    """Compute routing values from the previous wave using normalized substrings."""
    passages = tuple(map(normalize, evidence))
    values = []
    for card in board:
        if card.wave == wave - 1 and card.reader != reader:
            key = normalize(card.value)
            if key and any(key in passage for passage in passages):
                values.append(card.value)
    return tuple(dict.fromkeys(values))


def cone(board: Board, root: int) -> tuple[set[int], set[int]]:
    """Return the removed indices and the affected children with a surviving parent."""
    if not 0 <= root < len(board):
        raise IndexError(root)
    removed, shared = {root}, set()
    for i in sorted(range(len(board)), key=lambda j: board[j].wave):
        child = board[i]
        if child.wave <= board[root].wave:
            continue
        parents = {j for j, prior in enumerate(board)
                   if prior.wave == child.wave - 1 and prior.reader != child.reader
                   and prior.value in child.triggers}
        if parents and parents <= removed:
            removed.add(i)
        elif parents & removed:
            shared.add(i)
    return removed, shared


def candidates(aliases, encode):
    """Group aliases by identical completion token IDs, with no appended EOS.

    encode(text) must return the rollout tokenizer's IDs without special tokens.
    Retain each normalized alias in a group so any one of them can pass the gate.
    """
    groups = defaultdict(set)
    for alias in dict.fromkeys(aliases):
        ids = tuple(encode("ANSWER: " + alias))
        if not ids:
            raise ValueError("An answer sequence cannot be empty.")
        groups[ids].add(normalize(alias))
    return dict(groups)


def score(board: Board, stop_wave: int, groups, token_logp) -> Scores:
    """Sum products of token probabilities for distinct teacher-forced completions.

    token_logp(board, stop_wave, ids) returns one natural log probability per ID
    under the frozen policy and final-answer prompt for this question and board.
    Include the ANSWER prefix. Prefix-overlapping strings can sum to more than one.
    """
    values = {normalize(card.value) for card in board}
    ungated = gated = 0.0
    for ids, names in groups.items():
        logp = tuple(token_logp(board, stop_wave, ids))
        if len(logp) != len(ids) or any(not lp <= 0 for lp in logp):
            raise ValueError("Expected one nonpositive log probability per completion token.")
        probability = exp(sum(logp))
        ungated += probability
        if names & values:
            gated += probability
    return Scores(ungated, gated)


def exact_match(answer: str | None, aliases) -> int:
    """Evaluation, independent of the training gate."""
    return int(answer is not None and normalize(answer) in {normalize(a) for a in aliases})


def group_advantages(values) -> tuple[float, ...]:
    """Four rollouts of the same question. Exclude the current rollout from its baseline."""
    if len(values) != 4:
        raise ValueError("Group credit requires four rollout scores for one question.")
    return tuple(value - fsum(other for j, other in enumerate(values) if i != j) / 3
                 for i, value in enumerate(values))


def training_credit(traces, aliases, encode, token_logp, *, mode="revert", ungated=False):
    """Compute all reader and answerer advantages for one question.

    Modes are revert, card_only and group. The ungated switch affects readers
    alone. The reported card-only experiment used the gated score. Each posted
    card is erased from a fresh copy. The scorer must not regenerate other cards.
    """
    traces = tuple(traces)
    if mode not in {"revert", "card_only", "group"}:
        raise ValueError("Unknown credit mode.")
    if len({trace.question for trace in traces}) != 1:
        raise ValueError("Use a nonempty batch for a single question.")
    if mode == "group" and len(traces) != 4:
        raise ValueError("Group credit requires four rollouts.")
    aliases = tuple(aliases)
    groups = candidates(aliases, encode)
    factual = [score(t.board, t.stop_wave, groups, token_logp) for t in traces]

    def reader_score(pair):
        return pair.ungated if ungated else pair.gated

    if mode == "group":
        advantages = group_advantages([reader_score(pair) for pair in factual])
    results = []
    for i, (trace, full) in enumerate(zip(traces, factual, strict=True)):
        readers = []
        for root in trace.posts:
            if mode == "group":
                readers.append(advantages[i])  # includes NONE and rejected outputs
            elif root is None:
                readers.append(0.0)
            else:
                removed = {root} if mode == "card_only" else cone(trace.board, root)[0]
                edited = tuple(card for j, card in enumerate(trace.board) if j not in removed)
                after = score(edited, trace.stop_wave, groups, token_logp)
                readers.append(reader_score(full) - reader_score(after))
        values = {normalize(card.value) for card in trace.board}
        supported = [alias for alias in aliases if normalize(alias) in values]
        reward = exact_match(trace.answer, supported)
        answerer = (0.0,) * (trace.answer_calls - 1) + (reward - full.gated,)
        results.append(Credit(full, tuple(readers), answerer))
    return tuple(results)


def ppo_loss(actions) -> float:
    """Scalar minibatch objective only, without autograd or optimizer updates.

    Each action supplies (old token log probabilities, new token log probabilities,
    fixed scalar credit) for unpadded completion tokens. Sum and divide by 64.
    """
    terms = []
    for old, new, weight in actions:
        if not isfinite(weight):
            raise ValueError("Credit must be finite.")
        for before, after in zip(old, new, strict=True):
            if not (isfinite(before) and isfinite(after) and before <= 0 and after <= 0):
                raise ValueError("Expected finite nonpositive token log probabilities.")
            ratio = exp(after - before)
            clipped = max(0.8, min(1.2, ratio))
            terms.append(-min(ratio * weight, clipped * weight))
    return fsum(terms) / 64

