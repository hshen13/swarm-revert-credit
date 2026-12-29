"""Backward title credit and text reach for Amendment 13."""

from dataclasses import dataclass

from .ours_v4 import check_card, contains, sentences
from .ours_v4_credit import Evidence, Target, reader_writes
from .ours_v4_stage_a import construction_card
from .scoring import qa_normalize


@dataclass(frozen=True)
class RelayRoles:
    aliases: set
    last: set
    none: set
    credited: set


def backward_set(board, evidence, aliases, *, through_title):
    paragraphs = [paragraph.partition("\n")[0] for paragraph in evidence] if through_title else evidence
    reached = {i for i, card in enumerate(board) if qa_normalize(card["value"]) in aliases}
    pending = list(reached)
    while pending:
        member = board[pending.pop()]
        text = paragraphs[member["paragraph"]]
        for i, card in enumerate(board):
            if i not in reached and card["reader"] != member["reader"] and contains(card["value"], text):
                reached.add(i)
                pending.append(i)
    return reached


def relay_roles(item, task, hands, board):
    shares = ["\n\n".join(task.evidence[index] for index in hand) for hand in hands]
    aliases = {qa_normalize(answer) for answer in item.answers} - {""}
    credited = backward_set(board, task.evidence, aliases, through_title=True)
    reach = backward_set(board, task.evidence, aliases, through_title=False)
    reach_spans = [board[i][field] for i in reach for field in ("key", "value")]
    aliases_on_board = any(qa_normalize(card["value"]) in aliases for card in board)
    last = {slot for slot, share in enumerate(shares) if any(contains(alias, share) for alias in aliases)}
    none = {slot for slot, share in enumerate(shares) if aliases_on_board and slot not in last
            and not any(contains(span, share) for span in reach_spans)}
    assert credited <= reach, f"A44 title credit escaped text reach for {item.id}"
    overlap = none & {board[i]["reader"] for i in credited}
    assert not overlap, f"A44 bridge and none overlap for {item.id}, readers {sorted(overlap)}"
    return RelayRoles(aliases, last, none, credited)


def task_evidence(item, row, *, triggered_relay=False):
    assert item.split == "train"
    task = item.policy_input()
    hands = task.policy_evidence_indices(row["share_count"])
    board = row["waves"][-1]["board"]
    roles = relay_roles(item, task, hands, board)
    credited_writes = {(board[i]["reader"], board[i]["wave"]) for i in roles.credited}
    numbered = [sentences(task, hand) for hand in hands]
    target_text = dict.fromkeys(roles.none, "NONE")
    for slot in roles.last:
        found = [card for paragraph in hands[slot] if (card := construction_card(task, paragraph, item.answers))]
        if len(found) == 1:
            text = f'VALUE: {found[0]["value"]}'
            if check_card(text, slot, numbered[slot], task.question, (), (), value_only=True)[0] == "posted":
                target_text[slot] = text
    evidence, targets = [], []
    for wave, write in reader_writes(row):
        number, slot = wave["wave"], write["reader"]
        value = (write["card"] or {}).get("value", "")
        if slot in roles.last:
            role, correctness = "last", float(qa_normalize(value) in roles.aliases)
        elif write["posted"] and (slot, number) in credited_writes:
            role, correctness = "bridge", 1.0
        elif slot in roles.none:
            role, correctness = "none", float(write["check"] == "none")
        else:
            role = "undetermined"
            unlocated = number >= 2 and value and not any(contains(value, line.text) for line in numbered[slot])
            correctness = 0.0 if unlocated else None
        if triggered_relay and write["check"] == "duplicate_value":
            correctness = 0.0
        evidence.append(Evidence(role, number, write, correctness, False))
        if triggered_relay and role == "last" and any(
                qa_normalize(card["value"]) in roles.aliases for card in wave["board_before"]):
            continue
        if role in ("last", "none") and slot in target_text:
            targets.append(Target(role, write, target_text[slot]))
    return evidence, targets
