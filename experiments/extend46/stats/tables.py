"""Write reviewer-facing CSV files from the public four-arm summary."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import verify


def write(root, filename, rows):
    with (root/filename).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tables(data, root):
    verify(data)
    if root.exists():
        raise ValueError("Choose a fresh output directory")
    root.mkdir(parents=True)
    means, seeds, contrast, retention = [], [], [], []
    fields = ("n","correct","em_pct","f1_pct","available_mean","cards_mean","available_total","cards_total",
              "retention_pct","mean_retention_nonempty_pct","empty_boards","unchanged_boards","nonempty_sources",
              "prompt_tokens_mean","completion_tokens_mean","cut","cut_pct","parsable")
    for r in data["means"]:
        key = {k:r[k] for k in ("answerer","arm","rule","k")}
        means.append({**key, **{k:r[k] for k in fields}})
        for seed in r["per_seed"]:
            seeds.append({**key, "seed":seed["seed"], **{k:seed[k] for k in fields}})
    for r in data["capacity"]:
        for arm, pct in r["retention_pct"].items():
            retention.append({**{k:v for k,v in r.items() if k!="retention_pct"}, "arm":arm, "retention_pct":pct})
    for family in ("primary", "by_cap", "grid", "controls", "interaction"):
        for r in data.get(family, []):
            s = r.get("strict", {})
            lo,hi = s.get("ci95",(None,None))
            contrast.append(dict(family=family,answerer=r["answerer"],rule=r["rule"],k=r["k"],
                                 left=r["left"],right=r["right"],em_pp=r["em_pp"],
                                 lo=r["ci95"][0],hi=r["ci95"][1],f1_pp=r["f1_pp"],
                                 seed1=r["em_pp_per_seed"][0],seed2=r["em_pp_per_seed"][1],
                                 seed3=r["em_pp_per_seed"][2],p=r.get("p_two_sided"),
                                 p_holm=r.get("p_holm"),p_within_model=r.get("p_within_model"),
                                 strict_em_pp=s.get("em_pp"),strict_lo=lo,strict_hi=hi))
    for name, rows in (("means",means),("seeds",seeds),("retention",retention),("contrasts",contrast)):
        write(root,name+".csv",rows)
    return [len(t) for t in (means,seeds,retention,contrast)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    print("Means, seeds, retention and contrast counts:", tables(json.loads(args.summary.read_bytes()),args.directory))
