#!/bin/bash
set -eo pipefail
sha256sum --quiet -c freeze.sha256
source ./environment.sh
exec "$python" -Bu run_qa.py
