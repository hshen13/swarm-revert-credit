from .ours_a21 import aliases_on_board
from .scoring import qa_normalize

STEPS = 8

def synchronized_reward(answer, aliases, board):
    return int(answer is not None and qa_normalize(answer) in
               {qa_normalize(alias) for alias in aliases_on_board(aliases, board)})

def answerer_actions(row, aliases, factual):
    final = row["waves"][-1]
    return [(call, synchronized_reward(row["answer"], aliases, final["board"]) - factual if wave is final else 0.)
            for wave in row["waves"] for call in wave.get("answerer_samples", ())]
