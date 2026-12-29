from hashlib import sha256
import json
import re
from .episodes import Episode, Settings, body, final_instruction
from .ours_v2 import request as v2_request
from .runtime import ROOT, SEED
from .scoring import parse
from .tasks import stable_seed

PLAN = ROOT / "plan/smoke_v3.json"

PROMPTS = {
    "system": "Solve the task by following the instructions for your assigned role.",
    "reader": (
        'Report one fact from your share that is needed to answer the question given the board. '
        'Copy one complete sentence verbatim from your share, and choose a short answer span inside it. '
        'If you have nothing new to add, write NONE. Otherwise write only two lines:\n'
        'ANSWER: <short span>\nQUOTE: "<one sentence copied from the share>"'
    ),
    "answerer": (
        'Use the board to answer the question. Write only ANSWER: <shortest answer span> '
        'if the board has enough information, or MORE if you need more information.'
    ),
    "final": 'Use the board to answer the question. Write only ANSWER: <shortest answer span>.',
    "reference_default_suffix": "\nDo the parts one by one, then answer the task. ",
}

ANSWER = re.compile(r"ANSWER:[ \t]*\S[^\r\n]*", flags=re.IGNORECASE)

CALL_FIELDS = (
    "action", "text", "seed", "cap", "thinking", "temperature", "finish", "prompt_tokens",
    "cached_prompt_tokens", "completion_tokens", "start", "end", "sequence_start", "sequence_end",
    "first_token_time", "last_token_time", "wall_seconds", "gpu_seconds", "decode_seconds", "preemptions",
)

def read(path):
    return json.loads(path.read_text())

def source(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path.read_bytes()).hexdigest()}

def check_answer(text):
    text = text.strip()
    return parse(text, "T1") if ANSWER.fullmatch(text) else None

def compact(call):
    details = {key: call[key] for key in CALL_FIELDS if key in call}
    details.setdefault("sequence_start", call["start"])
    details.setdefault("sequence_end", call["end"])
    return details

def reference_request(base, label, item, plan, *, benchmark="musique"):
    task = item.policy_input()
    settings = plan["reference_settings"][base]
    prompt = body(task, all_evidence=True)
    instruction = final_instruction("T1" if benchmark == "browsecomp_plus" else task.task)
    if label == "default":
        return v2_request(task.id, f"{base}:{benchmark}:b16:0", "reference",
                          prompt + plan["prompts"]["reference_default_suffix"] + instruction,
                          settings["default_cap"])
    arm = "I0-think-long" if label == "long_thinking" else "I0"
    episode = Episode(task, 0, Settings(arm, seed=stable_seed(SEED, benchmark, "P-1")))
    return episode.request("sample:0", prompt + "\n" + instruction,
                           settings[f"{label}_cap"], thinking=label == "long_thinking")
