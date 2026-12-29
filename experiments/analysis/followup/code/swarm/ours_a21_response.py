from math import exp
from . import ours_a21 as law
from .ours_v4 import VALUE_PROMPTS, answer_request

def final_board_request(item, row, cards):
    return answer_request(item.policy_input(), row["episode"], row["waves"][-1]["wave"],
                          cards, True, VALUE_PROMPTS, prime=True)

def sync_query(tokenizer, item, request, cards, index):
    prefix = law.request_ids(tokenizer, request)
    aliases = list(dict.fromkeys(item.answers))
    actions = {}
    for alias in aliases:
        action = law.candidate(tokenizer, prefix, f"ANSWER: {alias}")
        actions.setdefault(tuple(action["completion_ids"]), (action, []))[1].append(alias)
    on_board = set(law.aliases_on_board(aliases, cards))
    return ([action for action, _ in actions.values()],
            (index, [bool(on_board.intersection(names)) for _, names in actions.values()]))

def board_queries(tokenizer, rows, items, *, include_empty_factual=False, include_edits=True, card_only=False):
    queries, boards, edits, shared_children = [], {}, {}, {}
    for row in rows:
        item = items[row["problem"]]
        episode = row["episode"]
        final = row["waves"][-1]
        board = final["board"]
        writes = {(wave["wave"], write["reader"]): write for wave, write in law.stage_d.reader_writes(row)}
        active = [(wave, reader) for (wave, reader), write in writes.items() if write["posted"]]
        keys = {(card["wave"], card["reader"]): i for i, card in enumerate(board)}
        def enqueue(cards):
            request = final_board_request(item, row, cards)
            actions, selection = sync_query(tokenizer, item, request, cards, len(queries))
            queries.append(actions)
            return selection

        if active or include_empty_factual:
            boards[episode] = enqueue(board)
        for wave, reader in active if include_edits else ():
            root = keys[wave, reader]
            remove, shared = ({root}, set()) if card_only else law.cone(board, writes, root)
            edits[episode, wave, reader] = enqueue([card for i, card in enumerate(board) if i not in remove])
            shared_children[episode, wave, reader] = shared
    return queries, boards, edits, shared_children

def probabilities(scores, selection):
    index, sync = selection
    p = [exp(logp) for logp in scores[index]]
    return sum(p), sum(weight for weight, exact in zip(p, sync, strict=True) if exact)
