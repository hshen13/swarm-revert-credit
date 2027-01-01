from collections import defaultdict
from . import ours_v4_train as stage_d
from .runtime import prompt_ids
from .scoring import qa_normalize

def trigger_parents(board, previous, wave, reader, triggers):
    return {i for i in previous if board[i]["wave"] == wave - 1 and board[i]["value"] in triggers
            and board[i]["reader"] != reader}

def cone(board, writes, root):
    """A child survives when any recorded trigger survives outside the cone."""
    removed, shared = {root}, set()
    by_wave = defaultdict(list)
    for index, card in enumerate(board):
        by_wave[card["wave"]].append(index)
    for wave in sorted(by_wave):
        if wave <= board[root]["wave"]:
            continue
        for child in by_wave[wave]:
            triggers = writes[wave, board[child]["reader"]]["triggers"]
            parents = trigger_parents(board, by_wave[wave - 1], wave, board[child]["reader"], triggers)
            if parents & removed:
                if parents <= removed:
                    removed.add(child)
                else:
                    shared.add(child)
    return removed, shared

def request_ids(tokenizer, request):
    return prompt_ids(tokenizer, request.text, request.thinking, system=request.system)

def candidate(tokenizer, prefix, text):
    completion = tokenizer.encode(text, add_special_tokens=False)
    assert completion
    return {"prompt_ids": prefix, "completion_ids": completion, "temperature": 1.0}

def aliases_on_board(aliases, board):
    values = {qa_normalize(card["value"]) for card in board}
    return [alias for alias in aliases if qa_normalize(alias) in values]
