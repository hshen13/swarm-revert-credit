#!/bin/bash
# Only a time-limit is restartable. Never skip an error or a pending lease.
set -euo pipefail
exec 8>timeout-watch.lock
flock -n 8
waitfor() {
    while [[ -e queue/$1.running ]]; do test ! -e STOP; sleep 30; done
    test -f "queue/$1.exit"
}
waitfor qa35
if [[ $(cat queue/qa35.exit) == 0 ]]; then echo "No continuation needed";exit 0;fi
test "$(cat queue/qa35.exit)" = 124
waitfor read35
waitfor team35
test ! -e STOP
test ! -e out/read
test ! -e out/solo
test ! -e allocation/out/sendA
sha256sum -c --quiet freeze.sha256 follow.sha256 team.sha256
date -u
echo "Continuing after timeout with new tickets"
bash start.sh live
bash follow.sh
bash team.sh run
