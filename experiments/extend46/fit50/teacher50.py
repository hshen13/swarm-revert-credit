"""Canonical, arm-independent likelihoods on a fixed block of training trajectories."""
import json
import math
from hashlib import sha256
from .teacher48 import score_board_queries
from .ours_a21_response import board_queries

PATH = "trainer_union50"


def union_score(arm, tokenizer, trainer, rows, items, export, folder):
    from .learning46 import paired_queries, GROUP, PAIR

    def base(edited, direct):
        return (*board_queries(tokenizer, rows, items, include_empty_factual=True,
                               include_edits=edited, card_only=direct), {}, {})

    # Candidate labels only enter here, after the generation process has returned.
    plans = dict(D=base(True, True), H=base(True, False),
                 P=paired_queries(tokenizer, rows, items), G=base(False, False))
    mode = ("D" if arm == "F-CS" else "P" if arm in PAIR else "G" if arm in GROUP else "H")
    unique, keys, index = [], {}, {}
    for which, plan in plans.items():
        index[which] = []
        for group in plan[0]:
            if not group:
                raise ValueError("missing teacher input")
            indices = []
            for c in group:
                key = (tuple(c["prompt_ids"]), tuple(c["completion_ids"]))
                if not all(key) or c["temperature"] != 1 or c.get("terminal_token_ids"):
                    raise ValueError("invalid teacher input")
                if key not in keys:
                    keys[key] = len(unique)
                    unique.append([c])
                indices.append(keys[key])
            index[which].append(indices)

    physical = score_board_queries(trainer, export, unique, folder)
    flat = [g[0] for g in physical["trainer_calls"]]
    h = sha256(json.dumps([flat, index, physical["microbatches"]], sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    logical = [[flat[i] for i in g] for g in index[mode]]
    scored = dict(physical, union_calls=flat, union_index=index, union_sha256=h,
                  trainer_calls=logical, score_paths=[PATH]*len(logical),
                  log_scores=[[math.fsum(c["tokens"]) for c in g] for g in logical],
                  scorer_stack=dict(physical["scorer_stack"], backend=PATH))
    return plans[mode], scored
