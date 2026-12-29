"""I8 keyed cards, checked board, and batched reader waves."""
import re
from dataclasses import dataclass

from .engine import Request
from .episodes import body
from .ours_v3 import PROMPTS as I7_PROMPTS, check_answer, compact
from .runtime import SEED
from .scoring import qa_normalize, score_problem
from .tasks import stable_seed

READER_CAP, ANSWER_CAP, MAX_WAVES = 32, 16, 4
CARD = re.compile(r"KEY:[ \t]*(?P<key>[^|\r\n]+)\|[ \t]*VALUE:[ \t]*(?P<value>[^|\r\n]+)\|[ \t]*S:[ \t]*(?P<number>[0-9]+)")
PRIME_CARD = re.compile(r"KEY:[ \t]*(?P<key>[^|\r\n]+)\|[ \t]*VALUE:[ \t]*(?P<value>[^|\r\n]+)")
VALUE_CARD = re.compile(r"VALUE:[ \t]*(?P<value>[^|\r\n]+)")
SENTENCES = re.compile(r"(?<=[.!?])\s+")
PROMPTS = {
    **{name: I7_PROMPTS[name] for name in ("system", "answerer", "final")},
    "reader": (
        "Report one fact from your share that is needed to answer the question given the board. "
        "KEY is an entity of the question or a VALUE already on the board. "
        "VALUE is the new entity as it appears in the evidence. "
        "S is the number of the sentence in your share stating the fact. "
        "Write only one line: KEY: <span> | VALUE: <span> | S: <number>\n"
        "If you have nothing new to add, write only NONE."
    ),
}
PRIME_PROMPTS = {
    **PROMPTS,
    "reader": PROMPTS["reader"].replace("S is the number of the sentence in your share stating the fact. ", "")
                              .replace(" | S: <number>", ""),
}
VALUE_PROMPTS = {
    **PROMPTS,
    "reader": ("Report one fact from your share that is needed to answer the question given the board. "
               "VALUE is the new entity as it appears in the evidence. Write only one line: VALUE: <span>\n"
               "If you have nothing new to add, write only NONE."),
}


@dataclass(frozen=True)
class Sentence:
    number: int
    paragraph: int
    paragraph_text: str
    text: str


def sentences(task, hand):
    numbered = []
    for paragraph in hand:
        _, _, text = task.evidence[paragraph].partition("\n")
        for sentence in SENTENCES.split(text.strip()):
            if sentence:
                numbered.append(Sentence(len(numbered) + 1, paragraph, task.evidence[paragraph], sentence))
    return tuple(numbered)


def render_share(task, hand, numbered, *, prime=False):
    if prime:
        return "\n\n".join(task.evidence[index] for index in hand)
    return "\n\n".join(
        "\n".join([task.evidence[index].partition("\n")[0],
                   *(f"[{line.number}] {line.text}" for line in numbered if line.paragraph == index)])
        for index in hand
    )


def contains(span, text):
    span = qa_normalize(span)
    return bool(span and span in qa_normalize(text))


def value_verified_indices(board, evidence, answers):
    """Propagate verification to another reader's paragraph containing a verified VALUE."""
    gold = {qa_normalize(answer) for answer in answers} - {""}
    verified = {i for i, card in enumerate(board) if qa_normalize(card["value"]) in gold}
    while True:
        added = {j for j, card in enumerate(board) if j not in verified and any(
            card["reader"] != board[i]["reader"] and contains(board[i]["value"], evidence[card["paragraph"]])
            for i in verified)}
        if not added:
            return verified
        verified.update(added)


def repeated_value(value, board):
    normalized = qa_normalize(value)
    return any(normalized == qa_normalize(card["value"]) for card in board)


def check_card(text, reader, numbered, question, prior_board, accepted, *, prime=False, value_only=False,
               reject_duplicate_value=False):
    """Check novelty in posting order and record links only to the observed board."""
    text = text.strip()
    if text == "NONE":
        return "none", None, False, []
    match = (VALUE_CARD if value_only else PRIME_CARD if prime else CARD).fullmatch(text)
    if match is None or not all(span.strip() for span in match.groupdict().values()):
        return "format", None, False, []
    value = match["value"].strip()
    normal_value = qa_normalize(value)
    card = {"value": value, "reader": reader}
    if value_only:
        duplicate = reject_duplicate_value and repeated_value(value, prior_board)
        line = next((line for line in numbered if contains(value, line.text)), None)
        if line is None:
            return "duplicate_value" if duplicate else "sentence_not_located", card, False, []
        key = line.paragraph_text.partition("\n")[0]
        card.update(key=key, paragraph=line.paragraph, sentence=line.text)
        question_match = bool(set(qa_normalize(question).split()) & set(qa_normalize(f"{key} {line.text}").split()))
        board_matches = [{"reader": c["reader"], "wave": c["wave"]}
                         for c in prior_board if contains(c["value"], line.paragraph_text)]
        if duplicate:
            return "duplicate_value", card, question_match, board_matches
    else:
        key = match["key"].strip()
        card["key"] = key
        question_match = contains(key, question)
        board_matches = [{"reader": c["reader"], "wave": c["wave"]} for c in prior_board
                         if (qa_normalize(key) == qa_normalize(c["value"]) if prime else contains(key, c["value"]))]
    normal_key = qa_normalize(key)
    if prime or value_only:
        if normal_key == normal_value:
            return "value_equals_key", card, question_match, board_matches
        if not value_only:
            line = next((line for line in numbered if contains(value, line.text)
                         and contains(key, line.paragraph_text)), None)
            if line is None:
                return "sentence_not_located", card, question_match, board_matches
    else:
        number = int(match["number"])
        card["sentence_number"] = number
        if not 1 <= number <= len(numbered):
            return "sentence_missing", card, question_match, board_matches
        line = numbered[number - 1]
    card.update(paragraph=line.paragraph, sentence=line.text)
    prior = [*prior_board, *accepted]
    if not (prime or value_only) and not contains(value, line.text):
        status = "value_outside_sentence"
    elif not (prime or value_only) and not contains(key, line.paragraph_text):
        status = "key_outside_paragraph"
    elif any((qa_normalize(c["key"]), qa_normalize(c["value"])) == (normal_key, normal_value) for c in prior):
        status = "duplicate_pair"
    elif any(c["reader"] == reader and qa_normalize(c["value"]) == normal_value for c in prior):
        status = "duplicate_reader_value"
    else:
        status = "posted"
    return status, card, question_match, board_matches


def board_text(board, *, prime=False):
    if prime:
        return "".join(f'\n\n- {c["key"]} → {c["value"]}: "{c["sentence"]}"' for c in board)
    return "".join(f'\n\n[{c["reader"] + 1}] {c["key"]} → {c["value"]}: "{c["sentence"]}"' for c in board)


def make_request(task, episode, wave, role, text, cap, prompts, *, adapter, logprobs=None):
    action = f"wave:{wave}:{role}"
    return Request(task.id, episode, action, text, stable_seed(SEED, episode, action), cap,
                   adapter=adapter, system=prompts["system"], logprobs=logprobs)


def answer_request(task, episode, wave, board, final, prompts, *, prime=False):
    return make_request(task, episode, wave, "answerer",
                        body(task) + "\n\nBoard:" + board_text(board, prime=prime) + "\n\n" +
                        prompts["final" if final else "answerer"], ANSWER_CAP, prompts, adapter=False)


def reader_writes(task, wave, slots, outputs, numbered, shares, board, stop, gate,
                  *, replay=False, record_ids=False, prime=False, value_only=False,
                  reject_duplicate_value=False):
    writes, additions = [], []
    for slot, call in zip(slots, outputs, strict=True):
        share = slot % len(shares)
        status, card, question_match, board_matches = check_card(
            call["text"], slot, numbered[share], task.question, board, additions,
            prime=prime, value_only=value_only, reject_duplicate_value=reject_duplicate_value)
        write = {"reader": slot, "share": share, "share_chars": len(shares[share]),
                 "check": status, "card": card, "used": not stop, "posted": False, "call": compact(call),
                 "question_key_match": question_match, "board_key_matches": board_matches}
        if replay or record_ids:
            write["call"].update({key: call[key] for key in ("prompt_ids", "completion_ids")})
        if replay:
            write["call"]["sample_logprobs"] = call["sample_logprobs"]
        if status == "posted":
            if gate is not None and not gate(wave, write):
                write["check"] = "gate_rejected"
            else:
                additions.append({**card, "share": share, "wave": wave})
                write["posted"] = not stop
        writes.append(write)
    return writes, additions


def episode_waves(item, width, prompts, *, attempts=1, label="A1", ordinal=0, initial_board=(),
                  replay=False, gate=None, prime=False, value_only=False):
    task = item.policy_input()
    share_count = width // attempts
    hands = task.policy_evidence_indices(share_count)
    assert width == share_count * attempts and len(hands) == share_count
    numbered = [sentences(task, hand) for hand in hands]
    shares = [render_share(task, hand, lines, prime=prime or value_only)
              for hand, lines in zip(hands, numbered, strict=True)]
    assert all(shares), f"{item.id} has an empty evidence share at width {width}"
    episode = f"I8:{label}:{width}:{item.id}:{ordinal}"
    board, waves = list(initial_board), []
    finished_reading = False
    for wave in range(1, MAX_WAVES + 2):
        final = wave > MAX_WAVES or finished_reading
        reader_slots = [] if final else list(range(width))
        suffix = "\n\nBoard:" + board_text(board, prime=prime or value_only) + "\n\n" + prompts["reader"]
        queries = [make_request(task, episode, wave, f"reader:{slot}", body(task) +
                                "\nYour evidence:\n" + shares[slot % share_count] + suffix,
                                READER_CAP, prompts, adapter=True, logprobs=0 if replay else None)
                   for slot in reader_slots]
        if wave > 1 or final:
            queries.append(answer_request(task, episode, wave, board, final, prompts, prime=prime or value_only))
        outputs = yield queries
        reader_outputs = outputs[:len(reader_slots)]
        answerer = compact(outputs[-1]) if len(outputs) > len(reader_slots) else None
        answer = check_answer(answerer["text"]) if answerer else None
        stop = answer is not None or final
        writes, additions = reader_writes(task, wave, reader_slots, reader_outputs, numbered,
                                          shares, board, stop, gate, replay=replay,
                                          prime=prime, value_only=value_only)
        prior_board = board.copy()
        if not stop:
            board.extend(additions)
        start, engine_end = min(c["start"] for c in outputs), max(c["end"] for c in outputs)
        task_end = answerer["sequence_end"] if stop else engine_end
        waves.append({"wave": wave, "readers": writes, "answerer": answerer, "final_answerer": final,
                      "board_before": prior_board, "board": board.copy(), "start": start,
                      "engine_end": engine_end, "task_end": task_end})
        if stop:
            break
        finished_reading = not additions
    em, f1 = score_problem(answer, item)
    return {"cell": label, "problem": item.id, "episode": episode, "width": width, "share_count": share_count,
            "waves": waves, "answer": answer, "em": em, "f1": f1, "parsable": answer is not None,
            "seconds": max(0.0, task_end - waves[0]["start"]),
            "engine_seconds": engine_end - waves[0]["start"]}


def run_item(engine, item, width, prompts, **options):
    episode = episode_waves(item, width, prompts, **options)
    try:
        queries = next(episode)
        while True:
            queries = episode.send(engine.generate(queries))
    except StopIteration as end:
        return end.value
