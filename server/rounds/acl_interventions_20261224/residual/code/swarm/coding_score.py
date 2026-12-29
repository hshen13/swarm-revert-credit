"""Score coding completions with held-out tests inside the FastCodeGeass runner."""
import base64
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import json
import pickletools
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

from fcg_runner.runner import Limits, run_candidate, system_runtime

from .runtime import ROOT

SANDBOX = ROOT / "results/runner/t4"
HARNESS = """import contextlib
import io
import json
import sys

sys.set_int_max_str_digits(20000)
with open('submission.py', encoding='utf-8') as stream:
    program = compile(stream.read(), 'submission.py', 'exec')
with open('call.json', encoding='utf-8') as stream:
    function, arguments = json.load(stream)
namespace = {'__name__': '__main__' if function is None else 'submission', '__file__': 'submission.py'}
if function is None:
    with open('input.txt', encoding='utf-8') as sys.stdin:
        exec(program, namespace)
else:
    with contextlib.redirect_stdout(io.StringIO()):
        exec(program, namespace)
        target = namespace.get(function)
        if target is None:
            target = getattr(namespace['Solution'](), function)
        value = target(*arguments)
    print(json.dumps(value, allow_nan=False))
"""


@lru_cache(maxsize=1)
def interpreter():
    return system_runtime()


def private_tests(encoded):
    if encoded.lstrip().startswith("["):
        return json.loads(encoded)
    compressed = base64.b64decode(encoded, validate=True)
    decoder = zlib.decompressobj()
    payload = decoder.decompress(compressed, 128 * 2**20)
    if not decoder.eof or decoder.unused_data:
        raise ValueError("Unexpected compressed test payload")
    strings = []
    for operation, argument, _ in pickletools.genops(payload):
        if operation.name in ("BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "UNICODE"):
            strings.append(argument)
        elif operation.name not in ("PROTO", "FRAME", "MEMOIZE", "BINPUT", "LONG_BINPUT", "PUT", "STOP"):
            raise ValueError(f"Unexpected test payload format at {operation.name}")
    if len(strings) != 1:
        raise ValueError("Expected one serialized test string")
    return json.loads(strings[0])


def stdio_match(actual, expected, livecodebench):
    if isinstance(expected, list):
        expected = "\n".join(map(str, expected))
    if not isinstance(expected, str):
        expected = str(expected)
    actual_lines = [line.strip() for line in actual.strip().splitlines()]
    expected_lines = [line.strip() for line in expected.strip().splitlines()]
    if actual_lines == expected_lines:
        return True
    if not livecodebench or len(actual_lines) != len(expected_lines):
        return False
    try:
        return all([Decimal(token) for token in a.split()] == [Decimal(token) for token in b.split()]
                   for a, b in zip(actual_lines, expected_lines, strict=True))
    except InvalidOperation:
        return False


def check_case(source, function, given, expected, livecodebench, directory):
    if function is not None and livecodebench:
        given = [json.loads(line) for line in given.split("\n")]
        expected = json.loads(expected)
    if function is None:
        given = "\n".join(map(str, given)) if isinstance(given, list) else str(given)
        args, stdin = [], given if given.endswith("\n") else given + "\n"
    else:
        args, stdin = given, ""
    seconds = 6 if livecodebench else 4
    limits = Limits(wall_seconds=seconds + 1, cpu_seconds=seconds, address_bytes=512 * 2**20,
                    output_bytes=16 * 2**20)
    result = run_candidate(HARNESS, directory, limits=limits, runtime=interpreter(), writable=False,
                           data={"submission.py": source, "input.txt": stdin,
                                 "call.json": json.dumps([function, args])})
    if result["returncode"] == 125 and result["stderr"].startswith("confinement_setup_failed:"):
        raise RuntimeError("T4 scorer could not establish confinement")
    if result["status"] != "ok":
        return False
    if function is None:
        return stdio_match(result["stdout"], expected, livecodebench)
    try:
        answer = json.loads(result["stdout"])
    except ValueError:
        return False
    return answer == expected


def passes(source, test_record):
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(20000)
    try:
        tests = json.loads(test_record)
        function = tests.get("fn_name")
        livecodebench = "public" in tests
        if livecodebench:
            cases = json.loads(tests["public"]) + private_tests(tests["private"])
            pairs = [(case["input"], case["output"]) for case in cases]
        else:
            pairs = list(zip(tests["inputs"], tests["outputs"], strict=True))
        if not pairs:
            raise ValueError("T4 problem has no tests")
        SANDBOX.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=SANDBOX) as location:
            directory = Path(location)
            directory.chmod(0o711)
            return all(check_case(source, function, given, expected, livecodebench, directory)
                       for given, expected in pairs)
    finally:
        sys.set_int_max_str_digits(previous)
