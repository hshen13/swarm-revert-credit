"""Freeze the Amendment 29 manuscript inventory and family split."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import re
from subprocess import check_output

import yaml

from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json

URL = "https://github.com/openai/math"
COMMIT = "231fff3d84657fd4e36282e32c099d048bbe6b68"
SEED = 20261208
TRAIN_COUNT = 100
CHECKOUT = ROOT / "ext/oai_math"
OUT = ROOT / "data/oai_math"
SOURCES = ROOT / "data/raw/oai_math/SOURCES.json"
SPLIT = OUT / "split.json"
AMENDMENT = ROOT / "amend/AMENDMENT_29_openai_math_benchmark.md"
CONTENTS_FAMILY = re.compile(r"^(?:<a [^>]+></a>)?\*\*(\d{3})\. ")
CONTENTS_PAPER = re.compile(r"^&emsp;\[.*\]\((preprints/.+\.pdf)\)(?: — secondary writeup)?$")
OVERVIEW_FIELD = re.compile(r"^\\cataloguesection\{([^}]+)\}")
OVERVIEW_FAMILY = re.compile(r"^\\resultentry\{(\d{3})\}")


def fields(checkout):
    mapping, field = {}, None
    for line in (checkout / "overview.tex").read_text().splitlines():
        if heading := OVERVIEW_FIELD.match(line):
            field = heading[1]
        if entry := OVERVIEW_FAMILY.match(line):
            assert field is not None and entry[1] not in mapping
            mapping[entry[1]] = field
    return mapping


def manuscript_families(checkout):
    mapping = fields(checkout)
    verified = {entry["id"].removeprefix("../")
                for entry in yaml.safe_load((checkout / "lean/formalization.yaml").read_text())["sources"]}
    families, ids = {}, set()
    for line in (checkout / "CONTENTS.md").read_text().splitlines():
        if match := CONTENTS_FAMILY.match(line):
            family = match[1]
            assert family not in families
            families[family] = []
        elif line.startswith("&emsp;"):
            paper = CONTENTS_PAPER.fullmatch(line)[1]
            assert paper not in ids
            ids.add(paper)
            families[family].append({"id": paper, "field": mapping[family], "verified": paper in verified})
    assert len(families) == 376 and len(ids) == 736 and all(families.values())
    assert set(families) == set(mapping)
    return families


def freeze(families):
    order = list(families)
    Random(SEED).shuffle(order)
    count = 0
    train = set()
    for family in order:
        size = len(families[family])
        if count + size <= TRAIN_COUNT:
            train.add(family)
            count += size
            if count == TRAIN_COUNT:
                break
    splits = {"train": {}, "validation": {}}
    for family, papers in families.items():
        splits["train" if family in train else "validation"][family] = papers
    return {"seed": SEED, "family_input_order": "CONTENTS.md order", "family_shuffle": order,
            "counts": {name: {"families": len(groups), "manuscripts": sum(map(len, groups.values()))}
                       for name, groups in splits.items()}, **splits}


def record_sources():
    revision = check_output(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        raise ValueError(f"OAI-Math source revision {revision} differs from the registered pin")
    paths = [CHECKOUT / path for path in ("CONTENTS.md", "overview.tex", "lean/formalization.yaml", "LICENSE")]
    paths.extend(path for path in (CHECKOUT / "preprints").rglob("*") if path.suffix in (".tex", ".bib"))
    files = []
    for path in sorted(paths):
        contents = path.read_bytes()
        files.append({"path": str(path.relative_to(CHECKOUT)), "bytes": len(contents),
                      "sha256": sha256(contents).hexdigest()})
    manifest = {"url": URL, "commit": revision, "license": "Apache-2.0", "checkout": "blob-filtered sparse clone",
                "total_bytes": sum(row["bytes"] for row in files), "files": files}
    if SOURCES.is_file():
        assert read(SOURCES) == manifest
    else:
        write_json(SOURCES, manifest)


def prepare():
    record_sources()
    families = manuscript_families(CHECKOUT)
    plan = {**freeze(families), "inputs": [source(SOURCES), source(AMENDMENT), source(Path(__file__))]}
    if SPLIT.is_file():
        assert read(SPLIT) == plan
    else:
        write_json(SPLIT, plan)
    for name in ("train", "validation"):
        counts = Counter((paper["field"], paper["verified"])
                         for group in plan[name].values() for paper in group)
        print(name, plan["counts"][name], "Verified:", sum(n for (_, verified), n in counts.items() if verified))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare()


if __name__ == "__main__":
    guarded(main)
