"""Shared model configuration and process lifecycle."""
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
HUB = Path(os.environ.get("HF_HOME", ROOT / ".hf_home")) / "hub"
SEED = 20261126
MODELS = json.loads((ROOT / "plan/models.json").read_text())
MODEL_CATALOG = {**MODELS, **json.loads((ROOT / "plan/a27_models.json").read_text())}
SYSTEM = "Solve the problem using the available information. Follow the instructions for your role."


def snapshot(key):
    model = MODEL_CATALOG[key]
    name = model["repo"].replace("/", "--")
    return HUB / f"models--{name}" / "snapshots" / model["revision"]


def prompt_ids(tokenizer, user, thinking=False, system=SYSTEM):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False,
        enable_thinking=thinking,
    )


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def guarded(main):
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ["HF_HOME"] = str(HUB.parent)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    code = 1
    try:
        main()
        code = 0
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 1
    except BaseException:
        traceback.print_exc()
    finally:
        children = multiprocessing.active_children()
        for child in children:
            child.terminate()
        for child in children:
            child.join(timeout=3)
            if child.is_alive():
                child.kill()
                child.join()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
