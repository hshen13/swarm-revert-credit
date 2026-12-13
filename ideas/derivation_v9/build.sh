#!/bin/bash
# Upload the derivation folder to the server, compile with xelatex (three passes), fetch the PDF and a short report.
# Usage (Git Bash, from derivation_v9/):  bash build.sh
set -u
HOST="root@174.27.65.87"
OPTS=(-o BatchMode=yes -o ConnectTimeout=25 -o "HostKeyAlias=[174.27.185.39]:40038")
FILTER='vast.ai|Have fun|AI agents: READ|time stamp'
cd "$(dirname "$0")"
tar czf /tmp/claude_dv9.tgz --exclude='*.pdf' --exclude='build.sh' --exclude='./_*' .
scp "${OPTS[@]}" -P 40038 /tmp/claude_dv9.tgz "$HOST":/tmp/claude_dv9.tgz 2>&1 | grep -v -E "$FILTER"
ssh -n "${OPTS[@]}" -p 40038 "$HOST" '
cd /workspace/fcg_derivation_v9 && tar xzf /tmp/claude_dv9.tgz 2>/dev/null
for pass in 1 2 3; do
  timeout 600 xelatex -interaction=nonstopmode main.tex > build$pass.log 2>&1
  echo "pass $pass exit $?"
done
echo "--- errors"; grep -n -E "^!" -A4 build3.log | head -80
echo "--- pages"; grep -E "Output written" build3.log
echo "--- undefined references"; grep -E "LaTeX Warning: (Reference|Citation)" build3.log | sed -E "s/ on page.*//" | sort | uniq -c | sort -rn | head -60
echo "--- multiply defined"; grep -E "multiply.defined" build3.log | sort | uniq | head -20
echo "--- wide overfull boxes (>20pt)"; grep -E "Overfull .hbox \(([2-9][0-9]|[0-9]{3,})\." build3.log | wc -l
' 2>&1 | grep -v -E "$FILTER"
scp "${OPTS[@]}" -P 40038 "$HOST":/workspace/fcg_derivation_v9/main.pdf ./DERIVATION_v15.pdf 2>&1 | grep -v -E "$FILTER"
ls -la DERIVATION_v15.pdf
