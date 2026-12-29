"""Freeze the Amendment 25 held-out set and audit saved S boards on CPU."""

from collections import Counter, defaultdict
from dataclasses import replace
from random import Random

from . import ours_a22 as a22
from . import ours_v4_train as stage_d
from .ours_a13_relay import frontier
from .ours_a21 import cone
from .ours_v3 import read, source
from .ours_v4 import check_card, sentences
from .prepare_data import json_rows, musique_record
from .runtime import ROOT, guarded, write_json

OUT = ROOT / "results/a25"
RAW_DEV = ROOT / "data/raw/musique_dev.jsonl"
MANIFEST = OUT / "H300.json"
AMENDMENT = ROOT / "amend/AMENDMENT_25_review_checks.md"
SEED = 20261207


def answerable_dev():
    for row in json_rows(RAW_DEV):
        if row["answerable"]:
            yield f"musique:{row['id']}", row


def stratify(by_hop, mix, count, seed):
    population = sum(mix.values())
    quotas = {hop: divmod(count * size, population) for hop, size in mix.items()}
    missing = count - sum(n for n, _ in quotas.values())
    extras = sorted(quotas, key=lambda hop: (-quotas[hop][1], hop))[:missing]
    rng = Random(seed)
    ids = [item for hop in sorted(quotas)
           for item in rng.sample(sorted(by_hop[hop]), quotas[hop][0] + (hop in extras))]
    rng.shuffle(ids)
    return ids


def freeze_h300():
    old_dev = {item.id for item in stage_d.problems()}
    training = {task for step in range(1, 9) for task in stage_d.task_ids(step, "F")}
    by_hop, mix = defaultdict(list), Counter()
    labels = {}
    for task, row in answerable_dev():
        hop = len(row["question_decomposition"])
        assert task not in labels
        labels[task] = hop
        mix[hop] += 1
        if task not in old_dev and task not in training:
            by_hop[hop].append(task)
    raw_source = source(RAW_DEV)
    data_manifest = ROOT / "data/musique/manifest.json"
    assert raw_source["sha256"] == read(data_manifest)["source_sha256"][str(RAW_DEV)]
    ids = stratify(by_hop, mix, 300, SEED)
    assert len(ids) == len(set(ids)) == 300 and not set(ids) & (old_dev | training)
    manifest = {"seed": SEED, "ids": ids, "hop_counts": {str(h): n for h, n in Counter(labels[i] for i in ids).items()},
                "answerable_dev_hop_counts": {str(h): n for h, n in mix.items()},
                "eligible_hop_counts": {str(h): len(v) for h, v in by_hop.items()},
                "excluded_dev_ids": sorted(old_dev), "excluded_training_ids": sorted(training),
                "inputs": [raw_source, source(data_manifest), source(ROOT / "data/musique/dev.jsonl"),
                           source(stage_d.PLAN), source(AMENDMENT), source(ROOT / "code/swarm/ours_a25_cpu.py")]}
    if MANIFEST.exists():
        if read(MANIFEST) != manifest:
            raise ValueError("Existing H300 manifest differs from the registered sampling inputs")
    else:
        write_json(MANIFEST, manifest)
    return manifest


def h300():
    manifest = read(MANIFEST)
    ids = manifest["ids"]
    selected = set(ids)
    rows = {task: replace(musique_record(row), split="test", reference=None)
            for task, row in answerable_dev() if task in selected}
    return [rows[task] for task in ids]


def card_key(card):
    return card["wave"], card["reader"]


def audit_rollout(item, row):
    task = item.policy_input()
    hands = task.policy_evidence_indices(row["share_count"])
    numbered = [sentences(task, hand) for hand in hands]
    waves = row["waves"]
    board = waves[-1]["board"]
    writes = { (wave["wave"], write["reader"]): write for wave in waves for write in wave["readers"] }
    duplicates = [(wave, write) for wave in waves for write in wave["readers"]
                  if write["check"] in ("duplicate_value", "duplicate_pair", "duplicate_reader_value")]
    for root, card in enumerate(board):
        wave, reader = card_key(card)
        if wave == 0:
            continue
        write = writes[wave, reader]
        assert write["posted"]
        re_admitted = []
        for duplicate_wave, duplicate in duplicates:
            duplicate_number, slot = duplicate_wave["wave"], duplicate["reader"]
            if duplicate_number < wave or (duplicate_number == wave and slot <= reader):
                continue
            prior = [entry for entry in duplicate_wave["board_before"] if card_key(entry) != (wave, reader)]
            accepted = [entry for entry in duplicate_wave["board"]
                        if entry["wave"] == duplicate_number and entry["reader"] < slot
                        and card_key(entry) != (wave, reader)]
            status, *_ = check_card(duplicate["call"]["text"], slot, numbered[duplicate["share"]], task.question,
                                    prior, accepted, value_only=True, reject_duplicate_value=True)
            if status == "posted":
                re_admitted.append([duplicate_number, slot])
        removed, _ = cone(board, writes, root)
        removed_keys = {card_key(board[index]) for index in removed}
        follow = next((entry for entry in waves[wave:] if entry["answerer"] is not None), None)
        more_prompt_changed = more_becomes_final = False
        if follow and follow["answerer"]["text"].strip() == "MORE":
            prior = follow["board_before"]
            residual = [entry for entry in prior if card_key(entry) not in removed_keys]
            more_prompt_changed = residual != prior
            more_becomes_final = (not follow["final_answerer"] and
                                  not frontier(task.evidence, hands, residual, follow["wave"]))
        yield {"episode": row["episode"], "problem": item.id, "wave": wave, "reader": reader,
               "duplicate_re_admitted": bool(re_admitted), "duplicate_slots": re_admitted,
               "multiple_wake_values": len(set(write["triggers"])) > 1,
               "more_prompt_changed": more_prompt_changed, "more_becomes_final": more_becomes_final}


def audit_s():
    paths = [a22.OUT / "S" / f"update_{step}/rollout.json" for step in range(1, 9)]
    events, updates = [], []
    fields = ("duplicate_re_admitted", "multiple_wake_values", "more_prompt_changed", "more_becomes_final")
    for step, path in enumerate(paths, 1):
        rows = read(path)["rows"]
        assert len(rows) == 64
        items = {item.id: item for item in stage_d.train_items(dict.fromkeys(row["problem"] for row in rows))}
        observed = [{"update": step, **event} for row in rows for event in audit_rollout(items[row["problem"]], row)]
        updates.append({"update": step, "rollouts": len(rows), "posted_cards": len(observed),
                        **{field: sum(event[field] for event in observed) for field in fields}})
        events.extend(observed)
    result = {"posted_cards": len(events), **{field: sum(event[field] for event in events) for field in fields},
              "by_update": updates, "cards": events,
              "inputs": [source(path) for path in [*paths, ROOT / "data/musique/train.jsonl", AMENDMENT,
                                                    ROOT / "code/swarm/ours_a25_cpu.py"]]}
    write_json(OUT / "E0_deletion_audit.json", result)
    return result


def main():
    manifest = freeze_h300()
    audit = audit_s()
    print(f"H300 {source(MANIFEST)['sha256']} {manifest['hop_counts']}")
    print({key: value for key, value in audit.items() if isinstance(value, int)})


if __name__ == "__main__":
    guarded(main)
