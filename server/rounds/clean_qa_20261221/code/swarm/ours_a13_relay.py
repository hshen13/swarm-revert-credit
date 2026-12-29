"""Amendment 13 frontier relay and the I8″ serialized-answerer control."""

from dataclasses import replace
from itertools import islice

from .episodes import body
from .ours_v3 import check_answer, compact
from .ours_v4 import (MAX_WAVES, READER_CAP, VALUE_PROMPTS, answer_request, board_text,
                      contains, make_request, reader_writes, render_share, sentences)
from .runtime import SEED
from .scoring import score_problem
from .tasks import stable_seed


TRIGGER_INSTRUCTION = (
    "Your evidence mentions the board value(s): {values}. Report the fact your evidence gives about them "
    "that is needed to answer the question. Do not repeat a board value. VALUE is the new entity as it "
    "appears in the evidence. Write only one line: VALUE: <span>\n"
    "If you have nothing new to add, write only NONE."
)


def reader_triggers(evidence, hand, board, reader, wave):
    return list(dict.fromkeys(
        card["value"] for card in board if card["wave"] == wave - 1 and card["reader"] != reader
        and any(contains(card["value"], evidence[paragraph]) for paragraph in hand)))


def frontier(evidence, hands, board, wave):
    if wave <= 1:
        return []
    return [reader for reader, hand in enumerate(hands)
            if reader_triggers(evidence, hand, board, reader, wave)]


def reader_request(task, episode_id, wave, slot, share, board, values=(), *,
                   serial_control=False, closed=False, logprobs=None, attempt=None):
    evidence = "\nYour evidence:\n" + share
    instruction = "\n\n" + (TRIGGER_INSTRUCTION.format(values="; ".join(values))
                              if values else VALUE_PROMPTS["reader"])
    shared_board = "\n\nBoard:" + board_text(board, prime=True)
    if closed and values:
        text = body(task) + evidence + instruction
    elif serial_control:
        text = body(task) + evidence + shared_board + instruction
    else:
        text = body(task) + shared_board + "\n" + evidence + instruction
    role = f"reader:{slot}" if attempt is None else f"reader:{slot}:{attempt}"
    return make_request(task, episode_id, wave, role, text, READER_CAP,
                        VALUE_PROMPTS, adapter=True, logprobs=logprobs)


def closed_readers(task, hands, board, wave):
    if wave == 1:
        return [(slot, None) for slot in range(len(hands))]
    readers = []
    for slot, hand in enumerate(hands):
        triggers = {}
        for index, card in enumerate(board):
            if card["wave"] == wave - 1 and card["reader"] != slot and any(
                contains(card["value"], task.evidence[paragraph]) for paragraph in hand
            ):
                triggers.setdefault(card["value"], index)
        readers.extend((slot, parent) for parent in triggers.values())
    return readers


def closed_writes(task, wave, readers, responses, numbered, shares, board, *, record_ids):
    writes, additions = [], []
    for (slot, parent), response in zip(readers, responses, strict=True):
        ancestry = [] if parent is None else [*board[parent]["ancestors"], parent]
        [write], cards = reader_writes(task, wave, [slot], [response], numbered, shares,
                                      [board[index] for index in ancestry], False, None,
                                      record_ids=record_ids, value_only=True, reject_duplicate_value=True)
        write["triggers"] = [] if parent is None else [board[parent]["value"]]
        writes.append(write)
        additions.extend({**card, "ancestors": ancestry} for card in cards)
    return writes, additions


def episode(item, width, *, label="A1", ordinal=0, initial_board=(), replay=False,
            record_ids=False, gate=None, serial_control=False, train_answerer=False,
            triggered_relay=False, answerer_samples=4, answerer_seed=None, factual_prefix=(), edited_wave=None,
            excluded_readers=(), score_outcome=True, closed=False, wave1_only=False):
    task = item.policy_input()
    hands = task.policy_evidence_indices(width)
    numbered = [sentences(task, hand) for hand in hands]
    shares = [render_share(task, hand, lines, prime=True)
              for hand, lines in zip(hands, numbered, strict=True)]
    assert len(shares) == width
    episode_id = f"I8:{label}:{width}:{item.id}:{ordinal}"
    waves = list(factual_prefix)
    board = list(waves[-1]["board"] if waves else initial_board)
    posted_last_wave = not waves or any(write["posted"] for write in waves[-1]["readers"])
    answerer_index = sum(entry["answerer"] is not None for entry in waves)
    first_wave = len(waves) + 1
    for wave in range(first_wave, MAX_WAVES + 2):
        fixed = edited_wave if wave == first_wave else None
        slots = list(range(width))
        if wave1_only and wave > 1:
            slots = []
        elif wave > 1 and not serial_control:
            slots = frontier(task.evidence, hands, board, wave)
        if excluded_readers:
            slots = [slot for slot in slots if slot not in excluded_readers]
        if closed and not (wave1_only and wave > 1):
            readers = closed_readers(task, hands, board, wave)
            slots = [slot for slot, _ in readers]
        final = (wave > MAX_WAVES or not slots
                 or (serial_control and not posted_last_wave))
        ask = final or wave >= (2 if serial_control else 3)
        answers, reads = [], []
        answerer, answer = None, None
        if ask:
            if fixed is not None:
                # The answerer made its MORE decision before these reader writes.
                answers = fixed.get("answerer_samples", [fixed["answerer"]])
            else:
                request = answer_request(task, episode_id, wave, board, final, VALUE_PROMPTS, prime=True)
                if train_answerer:
                    request = replace(request, adapter=True, logprobs=0 if replay else None)
                queries = [request]
                if train_answerer and replay:
                    for index in range(1, answerer_samples):
                        action = f"{request.action}:{index}"
                        queries.append(replace(request, action=action, seed=stable_seed(SEED, episode_id, action)))
                    assert len({query.seed for query in queries}) == len(queries)
                if answerer_seed is not None:
                    queries = [replace(query, seed=answerer_seed(answerer_index, index, query))
                               for index, query in enumerate(queries)]
                answers = yield queries
            answerer_index += 1
            answerer = compact(answers[0])
            answer = check_answer(answerer["text"])
        stop = final or (ask and answerer["text"].strip() != "MORE")
        writes, additions = [], []
        prior_board = board.copy()
        if not stop and closed:
            reads = yield [reader_request(task, episode_id, wave, slot, shares[slot], (),
                                          () if parent is None else (board[parent]["value"],),
                                          closed=True, attempt=parent)
                           for slot, parent in readers]
            writes, additions = closed_writes(task, wave, readers, reads, numbered, shares, board,
                                              record_ids=record_ids)
        elif not stop:
            triggers = {slot: reader_triggers(task.evidence, hands[slot], board, slot, wave)
                        if triggered_relay else [] for slot in slots}
            if fixed is not None:
                assert board == fixed["board_before"]
                assert slots == [write["reader"] for write in fixed["readers"]]
                reads = [write["call"] for write in fixed["readers"]]
            else:
                requests = [reader_request(task, episode_id, wave, slot, shares[slot], board, triggers[slot],
                                           serial_control=serial_control, logprobs=0 if replay else None)
                            for slot in slots]
                reads = yield requests
            writes, additions = reader_writes(task, wave, slots, reads, numbered, shares, board,
                                              False, gate, replay=replay, record_ids=record_ids,
                                              value_only=True, reject_duplicate_value=triggered_relay)
            if triggered_relay:
                for write in writes:
                    write["triggers"] = triggers[write["reader"]]
        board.extend(additions)
        calls = [*answers, *reads]
        start, engine_end = min(c["start"] for c in calls), max(c["end"] for c in calls)
        task_end = answerer["sequence_end"] if stop else engine_end
        waves.append({"wave": wave, "readers": writes, "answerer": answerer, "final_answerer": final,
                      "board_before": prior_board, "board": board.copy(), "start": start,
                      "engine_end": engine_end, "task_end": task_end})
        if train_answerer and replay and answers:
            waves[-1]["answerer_samples"] = [
                {**compact(call), **{key: call[key] for key in
                    ("prompt_ids", "completion_ids", "sample_logprobs")}}
                for call in answers
            ]
        if stop:
            break
        posted_last_wave = bool(additions)
    em, f1 = score_problem(answer, item) if score_outcome else (None, None)
    return {"cell": label, "problem": item.id, "episode": episode_id, "width": width, "share_count": width,
            "waves": waves, "answer": answer, "em": em, "f1": f1, "parsable": answer is not None,
            "seconds": max(0.0, task_end - waves[0]["start"]), "engine_seconds": engine_end - waves[0]["start"]}


def run_item(engine, item, width, **options):
    return run_batch(engine, [(item, options.pop("ordinal", 0), options)], width)[0]


def run_batch(engine, indexed, width, *, seed_offset=0):
    """Batch concurrent readers across tasks and keep answerers in their own batches."""
    pending, rows = {}, [None] * len(indexed)
    for index, (item, ordinal, options) in enumerate(indexed):
        relay = episode(item, width, ordinal=ordinal, **options)
        pending[index] = (relay, next(relay))
    while pending:
        answerers = any(is_answerer(queries[0]) for _, queries in pending.values())
        group = [(index, relay, queries) for index, (relay, queries) in pending.items()
                 if is_answerer(queries[0]) == answerers]
        requests = [query for _, _, queries in group for query in queries]
        if seed_offset:
            requests = [replace(query, seed=query.seed + seed_offset) for query in requests]
        responses = iter(engine.generate(requests))
        for index, relay, queries in group:
            try:
                pending[index] = (relay, relay.send(list(islice(responses, len(queries)))))
            except StopIteration as finished:
                rows[index] = {**finished.value, "replicate": indexed[index][1]}
                del pending[index]
    return rows


def is_answerer(request):
    return request.action.split(":", 3)[2] == "answerer"
