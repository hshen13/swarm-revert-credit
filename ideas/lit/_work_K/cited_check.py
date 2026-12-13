"""Compare \\cite keys in paper_swarm/*.tex with the keys in references.bib."""
import re, glob, sys, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
P = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper_swarm"))
BS = chr(92)
pat = re.compile(re.escape(BS) + r"cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")
cited = {}
for fn in glob.glob(os.path.join(P, "*.tex")) + glob.glob(os.path.join(P, "sections", "*.tex")):
    t = open(fn, encoding="utf-8", errors="replace").read()
    for m in pat.finditer(t):
        for k in re.split(r"[,;]", m.group(1)):
            k = k.strip()
            if k:
                cited.setdefault(k, set()).add(os.path.basename(fn))
bib = set(re.findall(r"^@[a-z]+\{([^,]+),", open(os.path.join(P, "references.bib"), encoding="utf-8").read(), re.M))
print("cited", len(cited), "bib", len(bib))
print("CITED, NOT IN BIB:")
for k in sorted(cited):
    if k not in bib:
        print("  ", k, sorted(cited[k]))
print("IN BIB, NOT CITED:", len([k for k in bib if k not in cited]))
