"""Frozen-base report judging and LEAD-RL credit assignment."""

import json
from collections import defaultdict
from time import monotonic

from .credit import json_response
from .engine import Request
from .ours_a13 import TOKEN_FIELDS
from .ours_a19_credit import grpo_advantages, lead_reader_advantages
from .ours_v3 import compact, read
from .ours_v4 import board_text
from .runtime import write_json
from .tasks import stable_seed


INSTRUCTION = (
    "Review each reader report using only its supplied evidence and the question. Judge whether its report "
    "could help answer the question. Helpful reports establish a relevant supported fact or exclude a "
    "plausible candidate. Neutral reports are redundant, immaterial, uncertain, incomplete, or unsupported. "
    "Harmful reports make a materially misleading claim. A guess stays neutral even if it matches a reference "
    "answer. Return only a JSON array with one object per input id, with fields id, label (helpful, neutral, "
    "or harmful), confidence (0 to 1), decisive_claim, and justification.\n"
)
LABELS = {"helpful": 1, "neutral": 0, "harmful": -1}


def clipped(text, limit):
    return text if len(text) <= limit else text[:limit] + " [truncated]"


def judge_requests(item, row):
    assert item.split == "train"
    hands = item.policy_input().policy_evidence_indices(row["width"])
    for wave in row["waves"]:
        writes = [write for write in wave["readers"] if write["call"]["completion_ids"]
                  and write["call"]["finish"] == "stop" and write["call"]["text"].strip()]
        for offset in range(0, len(writes), 2):
            group = writes[offset:offset + 2]
            ids = [write["call"]["action"] for write in group]
            reports = [dict(id=action, question=clipped(item.question, 4000),
                            reference_answer=clipped(" | ".join(item.answers), 2000),
                            brief=clipped("Report a needed fact given this board:" +
                                          board_text(wave["board_before"], prime=True), 4000),
                            report=clipped(write["call"]["text"], 6000),
                            evidence=clipped("\n\n".join(item.evidence[p] for p in hands[write["reader"]]), 8000))
                       for write, action in zip(group, ids, strict=True)]
            action = f"lead:wave:{wave['wave']}:{offset}"
            request = Request(item.id, row["episode"], action, INSTRUCTION + json.dumps(reports, ensure_ascii=False),
                              stable_seed(group[0]["call"]["seed"], "LEAD"), 256, adapter=False, temperature=0.0)
            yield request, ids


def labels(text, ids):
    rows = json_response(text)
    if not isinstance(rows, list):
        return {}, False
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            return {}, False
        key, label, confidence = row.get("id"), row.get("label"), row.get("confidence")
        if key not in ids or key in result or not isinstance(label, str) or label not in LABELS or \
                type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            return {}, False
        result[key] = LABELS[label] if confidence >= 0.8 else 0
    return (result, True) if set(result) == set(ids) else ({}, False)


def judge_rollouts(engine, items, rows, destination):
    path = destination / "lead_judges.json"
    if path.is_file():
        return read(path)
    started = monotonic()
    requests = [entry for row in rows for entry in judge_requests(items[row["problem"]], row)]
    calls, grades = [], defaultdict(dict)
    for offset in range(0, len(requests), 64):
        group = requests[offset:offset + 64]
        replies = engine.generate([request for request, _ in group])
        for (request, ids), reply in zip(group, replies, strict=True):
            effective, valid = labels(reply["text"], ids)
            grades[request.episode].update(effective)
            calls.append({**compact(reply), "episode": request.episode, "parsable": valid, "report_ids": ids})
    elapsed = monotonic() - started
    result = {"calls": calls, "labels": grades, "gpu_seconds": elapsed, "wall_seconds": elapsed,
              **{field: sum(call[field] for call in calls) for field in TOKEN_FIELDS}}
    write_json(path, result)
    return result


def actions(rows, labels_by_episode, progress):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem"]].append(row)
    result = []
    for group in groups.values():
        team = grpo_advantages([row["em"] for row in group])
        for row, advantage in zip(group, team, strict=True):
            grades = labels_by_episode.get(row["episode"], {})
            readers = [write["call"] for wave in row["waves"] for write in wave["readers"]
                       if write["call"]["completion_ids"]]
            answerer = [wave["answerer_samples"][0] for wave in row["waves"] if wave["answerer"] is not None
                        and wave["answerer_samples"][0]["completion_ids"]]
            gated = lead_reader_advantages(advantage, [grades.get(call["action"], 0) for call in readers], progress)
            result.extend((call, value / len(call["completion_ids"]))
                          for call, value in zip(readers, gated, strict=True))
            answerer_tokens = sum(len(call["completion_ids"]) for call in answerer)
            result.extend((call, advantage / answerer_tokens) for call in answerer)
    return result
