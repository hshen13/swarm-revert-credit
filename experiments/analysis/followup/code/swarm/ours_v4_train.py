from .ours_v4_credit import reader_writes
from .ours_v4_stage_a import BASES, VALUE_PLAN
from .runtime import ROOT

PLAN = ROOT / "plan/train_v4pp.json"

def all_calls(row):
    if "waves" not in row:
        return [row["call"]]
    return [call for wave in row["waves"] for call in
            ([r["call"] for r in wave["readers"]] +
             wave.get("answerer_samples", [wave["answerer"]] if wave["answerer"] else []))]
