from dataclasses import dataclass, field
from .engine import Request
from .runtime import SEED
from .tasks import TaskInput, stable_seed

@dataclass(frozen=True)
class Settings:
    arm: str
    agents: int = 4
    rounds: int = 3
    post_cap: int = 128
    final_cap: int = 512
    think_cap: int | None = None
    placement: str = "a"
    engine: str = "E3"
    seed: int = SEED
    vote_samples: int | None = None
    role_suffix: bool = False

@dataclass
class Episode:
    task: TaskInput
    ordinal: int
    settings: Settings
    calls: list[dict] = field(default_factory=list)
    posts: list[tuple[int, int, str]] = field(default_factory=list)
    answer: str | None = None
    tied_answers: tuple[str, ...] = ()
    share_answers: tuple[str | None, ...] = ()
    vote_distinct: int | None = None
    kept_posts: list[tuple[int, int, str]] = field(default_factory=list)
    board_history: dict[int, tuple] = field(default_factory=dict)
    board_grades: dict[tuple[int, int], float] = field(default_factory=dict)
    post_tokens: dict[tuple[int, int], int] = field(default_factory=dict)
    board_probabilities: dict[int, float | None] = field(default_factory=dict)
    stopped_round: int | None = None

    @property
    def key(self):
        return f"{self.task.id}:{self.ordinal}"

    def request(self, action, text, cap, thinking=False, adapter=True, system=None):
        return Request(self.task.id, self.key, action, text,
                       stable_seed(self.settings.seed, self.key, action), cap, thinking, adapter, system)

def body(task, all_evidence=False):
    text = f"Problem:\n{task.question}\n"
    if all_evidence and task.evidence:
        text += "\nEvidence:\n" + "\n\n".join(task.evidence) + "\n"
    return text

def final_instruction(task):
    if task == "T5":
        return ("Give a brief explanation citing evidence docids in square brackets, followed by "
                "one line 'Exact Answer: <answer>' and one line 'Confidence: <0–100>%'.")
    if task == "T4":
        return "Return the complete Python program in one fenced Python code block."
    form = r" Use \boxed{...} for the mathematical answer." if task == "T2" else ""
    return 'Give your final answer on a single line using the format "Answer: <your answer>".' + form
