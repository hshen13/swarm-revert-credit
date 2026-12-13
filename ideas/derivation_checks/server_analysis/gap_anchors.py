# -*- coding: utf-8 -*-
"""Server-side extraction for chapter ch26 (why the swarm does not pull away from one agent).

Read-only, CPU only.  Run on 174.27 from /workspace/arr_swarm/code:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python /tmp/gap_anchors.py > /tmp/gap_anchors.json
Inputs: the corrected amendment-12 restart (train_a12_restart) of qwen35_9b, the untrained K=16 records (smoke_v4pp A1)
and the saved default one-agent reference (smoke_v3 default), all on the same 50 development items 51-100.
Gold hop annotations are read only to measure, as in the registered reports.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize

ROOT = Path("/workspace/arr_swarm")
RES = ROOT / "results"
RUN = RES / "train_a12_restart" / "qwen35_9b"
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))


def load(d):
    rows = {}
    for p in sorted(Path(d).glob("musique_*.json")):
        r = json.loads(p.read_text())
        rows[r["problem"]] = r
    return rows


def call_time(c):
    return {"pt": c["prompt_tokens"], "ct": c["cached_prompt_tokens"], "dt": c["completion_tokens"],
            "queue": c["sequence_start"] - c["start"], "prefill": c["first_token_time"] - c["sequence_start"],
            "decode": c["last_token_time"] - c["first_token_time"], "wall": c["end"] - c["start"]}


def last_reader(pid, r):
    hop = gold[pid][-1]
    hands = items[pid].policy_input().policy_evidence_indices(r["share_count"])
    slot = [s for s, h in enumerate(hands) if hop["paragraph"] in h][0]
    w = [x for x in r["waves"][0]["readers"] if x["share"] == slot][0]
    card = w["card"] or {}
    if w["check"] == "posted":
        if hop_fact(dict(card, wave=1), hop):
            kind = "right"
        elif card.get("paragraph") == hop["paragraph"]:
            kind = "other_span_same_paragraph"
        else:
            kind = "other_paragraph_in_share"
    else:
        kind = w["check"]
    return {"kind": kind, "paragraphs_in_share": len(hands[slot])}


def answer_kind(pid, r):
    """Why the answer is wrong when the last-hop fact is on the board."""
    a = qa_normalize(r["answer"] or "")
    aliases = {qa_normalize(x) for x in items[pid].answers} - {""}
    earlier = {qa_normalize(h.get("answer", "")) for h in gold[pid][:-1]} - {""}
    values = {qa_normalize(c["value"]) for c in r["waves"][-1]["board"]}
    if not a or a in {"more", "no information provided"} or "information" in a:
        return "abstain"
    if any(e and (e == a or e in a or a in e) for e in earlier):
        return "earlier_hop_entity"
    if any(x and (x in a or a in x) for x in aliases):
        return "span"
    if a in values:
        return "other_card"
    return "other"


def cell(rows):
    out = {}
    for pid, r in rows.items():
        hops = gold[pid]
        board = r["waves"][-1]["board"]
        posted = [any(hop_fact(c, h) for c in board) for h in hops]
        waves = []
        for w in r["waves"]:
            rc = [call_time(x["call"]) for x in w["readers"] if x.get("call")]
            wave = {"n": len(rc), "pt": sum(c["pt"] for c in rc), "ct": sum(c["ct"] for c in rc),
                    "dt": sum(c["dt"] for c in rc), "dt_max": max((c["dt"] for c in rc), default=0),
                    "wall": w["engine_end"] - w["start"],
                    "prefill_max": max((c["prefill"] for c in rc), default=0),
                    "decode_max": max((c["decode"] for c in rc), default=0),
                    "unused": sum(not x["used"] for x in w["readers"]),
                    "checks": dict(Counter(x["check"] for x in w["readers"]))}
            if w.get("answerer"):
                wave["answerer"] = call_time(w["answerer"])
            waves.append(wave)
        rec = {"em": r["em"], "f1": r["f1"], "seconds": r["seconds"], "hops": len(hops), "posted": posted,
               "last": posted[-1], "chain": all(posted),
               "lastw1": any(c["wave"] == 1 and hop_fact(c, hops[-1]) for c in r["waves"][0]["board"]),
               "cards": len(board), "hopcards": sum(any(hop_fact(c, h) for h in hops) for c in board),
               "waves": waves, "last_reader": last_reader(pid, r)}
        if rec["last"] and not r["em"]:
            rec["answer_kind"] = answer_kind(pid, r)
        out[pid] = rec
    return out


single = {pid: {"em": r["em"], "seconds": r["seconds"], "hops": len(gold[pid]), **call_time(r["call"])}
          for pid, r in load(RES / "smoke_v3" / "qwen35_9b" / "default").items()}
onea = {pid: {"em": r["em"], "seconds": r["seconds"], **call_time(r["call"])}
        for pid, r in load(RUN / "1A" / "evaluation_4" / "ungated").items()}
cells = {"U0": cell(load(RES / "smoke_v4pp" / "qwen35_9b" / "A1" / "k16")),
         "O2": cell(load(RUN / "O" / "evaluation_2" / "ungated")),
         "O4": cell(load(RUN / "O" / "evaluation_4" / "ungated")),
         "GT4": cell(load(RUN / "GT" / "evaluation_4" / "ungated"))}
roles = {u: json.loads((RUN / "O" / f"update_{u}" / "summary.json").read_text())["roles"] for u in (1, 2, 3, 4)}
critic = json.loads((RUN / "O" / "critic_4.json").read_text())["model"]
blocks = Counter()
for log in (ROOT / "logs").rglob("*"):
    if log.is_file():
        try:
            for m in re.finditer(r"Setting attention block size to (\d+) tokens", log.read_text(errors="ignore")):
                blocks[m.group(1)] += 1
        except OSError:
            pass
json.dump({"single": single, "onea4": onea, "cells": cells, "roles": roles, "critic4": critic,
           "critic_features": ["posted", "question_key_match", "board_key_matches", "wave", "completion_tokens",
                               "share_chars"],
           "attention_block_size_log_lines": dict(blocks)}, sys.stdout)
