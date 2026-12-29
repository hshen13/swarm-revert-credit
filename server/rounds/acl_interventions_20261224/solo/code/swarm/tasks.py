"""Dataset records, policy-visible inputs, and deterministic evidence allocation."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import random

from .runtime import ROOT, SEED

ARXIVMATH_MONTHS = tuple(f"arxivmath_{month:02d}26" for month in (1, 2, 3, 4, 5, 6, 8, 9, 10))
ARXIVMATH_TRAINING = "arxivmath_training"
T2_TEST_SETS = (*ARXIVMATH_MONTHS, "AIME26", "HMMT26", "smallmath")
TEST_ONLY = ("hiddenbench", "livecodebench", *T2_TEST_SETS)
T2_EXCLUSIONS = ROOT / "plan/matharena_gold_exclusions.json"


@lru_cache(maxsize=1)
def t2_exclusions():
    with T2_EXCLUSIONS.open() as stream:
        return json.load(stream)


def scorable_t2_tests():
    sets = t2_exclusions()["sets"]
    return tuple(name for name in T2_TEST_SETS if sets[f"{name}/test"]["scorable"])


def stable_seed(*parts):
    material = json.dumps(parts, separators=(",", ":"), ensure_ascii=False).encode()
    return int.from_bytes(hashlib.blake2s(material, digest_size=8).digest(), "big") >> 1


@dataclass(frozen=True)
class TaskInput:
    """Only text an agent may see is included in this object."""

    id: str
    task: str
    question: str
    evidence: tuple[str, ...]
    supporting: tuple[int, ...]

    def policy_evidence_indices(self, count):
        """Deal a shuffled sequence until at least two owners hold supporting evidence."""
        indices = list(range(len(self.evidence)))
        rng = random.Random(stable_seed(SEED, self.id, count, "evidence"))
        if count <= 0:
            raise ValueError("At least one agent is required")
        supporting = set(self.supporting)
        while True:
            rng.shuffle(indices)
            owners = {i % count for i, index in enumerate(indices) if index in supporting}
            if count == 1 or len(supporting) < 2 or len(owners) > 1:
                break
        hands = [[] for _ in range(count)]
        for seat, index in enumerate(indices):
            hands[seat % count].append(index)
        return tuple(tuple(hand) for hand in hands)

    def policy_evidence(self, count):
        return tuple("\n\n".join(self.evidence[index] for index in hand)
                     for hand in self.policy_evidence_indices(count))


@dataclass(frozen=True)
class Problem:
    id: str
    task: str
    split: str
    question: str
    answers: tuple[str, ...]
    evidence: tuple[str, ...] = ()
    supporting: tuple[int, ...] = ()
    reference: str | None = None
    coding_tests: str | None = None
    difficulty: str | None = None
    release_date: str | None = None

    def policy_input(self):
        return TaskInput(self.id, self.task, self.question, self.evidence, self.supporting)

    def judge_reference(self):
        assert self.split in ("dev", "train"), "References are only available to development or training judges"
        return self.reference


def load_problems(dataset, split, *, for_gold_check=False):
    excluded = ()
    if not for_gold_check and dataset in (*T2_TEST_SETS, ARXIVMATH_TRAINING):
        entry = t2_exclusions()["sets"][f"{dataset}/{split}"]
        if not entry["scorable"]:
            return
        excluded = frozenset(entry["excluded_ids"])
    path = ROOT / "data" / dataset / f"{split}.jsonl"
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["id"] in excluded:
                continue
            for key in ("answers", "evidence", "supporting"):
                if key in record:
                    record[key] = tuple(record[key])
            problem = Problem(**record, split=split)
            assert split in ("dev", "train") or problem.reference is None
            yield problem
