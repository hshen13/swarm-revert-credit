from .engine import Request
from .runtime import SEED
from .tasks import stable_seed

SYSTEM = "Solve the task by following the instructions for your assigned role."

def request(problem, run, action, text, cap, **options):
    options.setdefault("system", SYSTEM)
    return Request(problem, f"I6:{run}:{problem}", action, text,
                   stable_seed(SEED, "I6", run, problem, action), cap, **options)
