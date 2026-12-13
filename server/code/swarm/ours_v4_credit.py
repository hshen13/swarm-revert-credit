"""Amendment 11 Stage C reader roles and one-update credit rules."""
from collections import defaultdict
from dataclasses import dataclass
import re

from .ours_v4 import check_card, contains, sentences, value_verified_indices
from .ours_v4_stage_a import construction_card
from .scoring import qa_normalize


@dataclass(frozen=True)
class Evidence:
    role: str
    wave: int
    write: dict
    correctness: float | None
    independent_label: bool


@dataclass(frozen=True)
class Target:
    role: str
    write: dict
    text: str


def exact_span(text, aliases):
    """Find an answer span in its original spelling and punctuation."""
    words = list(re.finditer(r"\S+", text))
    for size in range(1, len(words) + 1):
        for start, end in zip(words, words[size - 1:]):
            span = text[start.start():end.end()]
            if qa_normalize(span) in aliases:
                return span
    return None


def reader_writes(row):
    for wave in row["waves"]:
        for write in wave["readers"]:
            yield wave, write


def verified_predecessor(item, row, *, value_only=False):
    aliases = {qa_normalize(answer) for answer in item.answers} - {""}
    board = row["waves"][-1]["board"]
    return next((card for card in board if any(
        terminal["reader"] != card["reader"] and qa_normalize(terminal["value"]) in aliases
        and (contains(terminal["value"], item.evidence[card["paragraph"]]) if value_only else
             contains(card["value"], terminal["key"])) for terminal in board)), None)


def verified_chain(board, question, terminals, evidence=None):
    """Follow checked keys back to a question entity using different readers at each link."""
    def prefix(index, visited):
        visited.add(index)
        card = board[index]
        if contains(card["key"], question):
            return (index,)
        for prior, other in enumerate(board):
            linked = (contains(card["value"], evidence[other["paragraph"]]) if evidence is not None else
                      contains(other["value"], card["key"]))
            if prior not in visited and other["reader"] != card["reader"] and linked:
                if chain := prefix(prior, visited):
                    return (*chain, index)
        return ()

    for terminal in terminals:
        if chain := prefix(terminal, set()):
            return tuple(board[i] for i in chain)
    return ()


def value_anchors(board, evidence, answers, hand, reader):
    other = [card for card in board if card["reader"] != reader]
    verified = value_verified_indices(other, evidence, answers)
    return [other[i] for i in sorted(verified) if any(
        contains(other[i]["value"], evidence[paragraph]) for paragraph in hand)]


def supports_anchor(card, anchor, evidence):
    return contains(anchor["value"], evidence[card["paragraph"]])


def task_evidence(item, row, *, prime=False, value_only=False):
    """Assign roles from the allocated evidence and other readers' checked cards."""
    assert item.split == "train"
    task = item.policy_input()
    width = row["width"]
    hands = task.policy_evidence_indices(width)
    shares = ["\n".join(task.evidence[i] for i in hand) for hand in hands]
    aliases = {qa_normalize(answer) for answer in item.answers} - {""}
    last = {slot for slot, share in enumerate(shares) if any(contains(alias, share) for alias in aliases)}
    board = row["waves"][-1]["board"]
    terminals = [index for index, card in enumerate(board) if card["reader"] in last and
                 qa_normalize(card["value"]) in aliases]
    chain = verified_chain(board, task.question, terminals, task.evidence if value_only else None)
    chain_spans = [card[field] for card in chain for field in ("key", "value")]
    predecessors = {}
    for slot, share in enumerate(shares):
        if slot in last and not value_only:
            continue
        if value_only:
            predecessors[slot] = value_anchors(board, task.evidence, item.answers, hands[slot], slot)
        else:
            predecessors[slot] = [board[i] for i in terminals if board[i]["reader"] != slot and
                                  contains(board[i]["key"], share)]
    observations = {wave["wave"]: wave["board_before"] for wave in row["waves"]}
    evidence, targets = [], []
    for wave, write in reader_writes(row):
        slot = write["reader"]
        card = write["card"] or {}
        value = card.get("value", "")
        links = predecessors.get(slot, [])
        if value_only:
            # A39 gives a supporting paragraph precedence regardless of the card's own VALUE.
            # An eligible reader posting outside all anchor paragraphs is verified wrong;
            # the reader's role still comes from its evidence.
            supporting = [link for link in links if write["check"] == "posted" and
                          supports_anchor(card, link, task.evidence)]
        else:
            supporting = [link for link in links if contains(value, link["key"])]
        independent_links = any(not any(post["reader"] == slot and post["wave"] == wave["wave"]
                                         for post in observations.get(link["wave"], ())) for link in links
                                 if not supporting or link in supporting)
        if slot in last:
            direct = qa_normalize(value) in aliases
            role, c, independent = "last", float(direct or bool(supporting)), direct or not supporting or independent_links
        elif links:
            role, c, independent = "before_last", float(bool(supporting)), independent_links
        elif chain and not any(contains(span, shares[slot]) for span in chain_spans):
            role, c, independent = "none", float(write["check"] == "none"), False
        else:
            role, c, independent = "undetermined", None, False
        evidence.append(Evidence(role, wave["wave"], write, c, independent))
        if wave["wave"] != 1:
            continue
        if role == "none":
            targets.append(Target(role, write, "NONE"))
        if role == "last":
            numbered = sentences(task, hands[slot])
            if value_only:
                found = [card for paragraph in hands[slot]
                         if (card := construction_card(task, paragraph, item.answers))]
                if len(found) != 1:
                    continue
                text = f'VALUE: {found[0]["value"]}'
            else:
                spans = [(line, span) for line in numbered if (span := exact_span(line.text, aliases))]
                if len(spans) != 1:
                    continue
                line, span = spans[0]
                title = task.evidence[line.paragraph].partition("\n")[0]
                text = f"KEY: {title} | VALUE: {span}"
                if not prime:
                    text += f" | S: {line.number}"
            status, _, _, _ = check_card(text, slot, numbered, task.question, (), (), prime=prime, value_only=value_only)
            if status == "posted":
                targets.append(Target(role, write, text))
    return evidence, targets, chain


def runtime_features(wave, write):
    return [float(write["check"] == "posted"), float(write["question_key_match"]),
            float(bool(write["board_key_matches"])), wave, write["call"]["completion_tokens"], write["share_chars"]]


def role_weights(sampled, constructed, grad_norm_sq):
    """Return coefficients of the sampled and constructed log likelihoods."""
    n = len(sampled)
    positive = sum(sampled)
    normalizer = positive + constructed
    if not normalizer:
        return [0.0] * n, 0.0
    norm_sum = sum(grad_norm_sq)
    b_star = sum(c * norm for c, norm in zip(sampled, grad_norm_sq, strict=True)) / norm_sum if norm_sum else 0.0
    p_hat = positive / n if n else 0.0
    baseline = p_hat / normalizer if n and p_hat < 2 * b_star else 0.0
    return [c / normalizer - baseline for c in sampled], 1 / normalizer


def comparison_credit(rows, arm):
    """Compute the registered comparison coefficients within each task."""
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["problem"]].append(row)
    actions = {}
    for problem, group in by_task.items():
        outcomes = [row["em"] for row in group]
        average = sum(outcomes) / len(outcomes)
        if arm == "1A":
            actions[problem] = [(row["call"], row["em"] - average) for row in group]
            continue
        writes = [(write, row["em"]) for row in group for _, write in reader_writes(row)]
        if arm == "MC":
            values = [float(write["check"] == "posted") for write, _ in writes]
            center = sum(values) / len(values)
            weights = [value - center for value in values]
        elif arm == "GT":
            weights = [success - average for _, success in writes]
        elif arm == "MX":
            weights = [success / average if average else 0.0 for _, success in writes]
        elif arm == "SF":
            weights = [success for _, success in writes]
        else:
            raise ValueError(f"Unknown Stage C comparison arm {arm}")
        actions[problem] = [(write["call"], weight) for (write, _), weight in zip(writes, weights, strict=True)]
    return actions
