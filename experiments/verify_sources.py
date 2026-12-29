"""Offline source integrity check. Does not import or run experiment modules."""
from hashlib import sha256
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
manifest = Path(__file__).with_name("SOURCES.sha256")
paths = set()
seen = set()
errors = []
old_crlf = 0
for entry in manifest.read_text(encoding="ascii").splitlines():
    expected, key = entry.split("  ", 1)
    path = root / key
    if key in paths or not path.resolve().is_relative_to(root) or not path.is_file():
        errors.append(key)
        continue
    paths.add(key)
    contents = path.read_bytes()
    # Only the pre-existing server/code tree used Git's platform-specific checkout.
    if sha256(contents).hexdigest() != expected and key.startswith("server/code/"):
        contents = contents.replace(b"\r\n", b"\n")
        old_crlf += 1
    if sha256(contents).hexdigest() != expected:
        errors.append(key)
        continue
    if key.endswith(".py") and expected not in seen:
        compile(contents, key, "exec", dont_inherit=True)
    seen.add(expected)

if errors or not seen:
    print("Missing, duplicated or changed files", *errors, sep="\n", file=sys.stderr)
    sys.exit(1)
print(f"Verified {len(paths)} files ({len(seen)} unique). Legacy CRLF conversions: {old_crlf}.")
