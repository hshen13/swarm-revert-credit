#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ -f queue/qa35.running ]]; do test ! -f STOP; sleep 20; done
test -f out/live.json
exec bash follow.sh
