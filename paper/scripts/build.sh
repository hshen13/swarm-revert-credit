#!/bin/bash
# Upload sources to 174.27 (/workspace/fcg_paper_swarm_build_v3), compile with pdflatex + bibtex, fetch main.pdf as
# main_draft_v3.pdf, print overfull boxes and undefined references, and render page PNGs into _render/.
set -e
cd "$(dirname "$0")/.."
OPTS=(-o BatchMode=yes -o ConnectTimeout=25 -o "HostKeyAlias=[174.27.185.39]:40038")
HOST=root@174.27.65.87
DIR=/workspace/fcg_paper_swarm_build_v3
tar cf - main.tex references.bib acl.sty acl_natbib.bst sections/*.tex figs/*.pdf 2>/dev/null \
  | ssh "${OPTS[@]}" -p 40038 $HOST "mkdir -p $DIR && cd $DIR && tar xmf -" 2>&1 | grep -v -E "vast.ai|Have fun|AI agents" || true
ssh -n "${OPTS[@]}" -p 40038 $HOST "cd $DIR && rm -f main.aux main.bbl && pdflatex -interaction=nonstopmode main.tex >/dev/null; bibtex main > bib.log; pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; grep -E '^!|Overfull|undefined' main.log | sort | uniq -c; grep -iE 'warning|error' bib.log; grep 'Output written' main.log" 2>&1 | grep -v -E "vast.ai|Have fun|AI agents" || true
scp -q "${OPTS[@]}" -P 40038 $HOST:$DIR/main.pdf main_draft_v3.pdf 2>&1 | grep -v -E "vast.ai|Have fun|AI agents" || true
python - <<'EOF'
import pymupdf, pathlib
out = pathlib.Path("_render"); out.mkdir(exist_ok=True)
doc = pymupdf.open("main_draft_v3.pdf")
for i, page in enumerate(doc):
    page.get_pixmap(dpi=110).save(out / f"p{i+1:02d}.png")
print("pages", len(doc))
EOF
