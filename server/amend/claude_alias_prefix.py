"""Read-only (CPU). How many training/dev items have an alias whose 'ANSWER: <alias>' token ids are a proper prefix
of another alias's ids (double counting in s_sync without EOS)."""
from swarm.ours_a19_train import UPDATES, stage_d
from swarm.ours_a21 import candidate
from transformers import AutoTokenizer
from swarm.policy import snapshot

tok = AutoTokenizer.from_pretrained(snapshot("qwen35_9b"), local_files_only=True)
ids = sorted(set(t for step in range(1, UPDATES + 1) for t in stage_d.task_ids(step, "F")))
items = stage_d.train_items(ids)
n = hit = 0
examples = []
for item in items:
    aliases = list(dict.fromkeys(item.answers))
    seqs = {a: tuple(candidate(tok, [], f"ANSWER: {a}")["completion_ids"]) for a in aliases}
    n += 1
    pairs = [(a, b) for a in aliases for b in aliases if a != b and len(seqs[a]) < len(seqs[b]) and seqs[b][:len(seqs[a])] == seqs[a]]
    if pairs:
        hit += 1
        if len(examples) < 5:
            examples.append((item.id, pairs[:2]))
print(f"training items {n}; items with a prefix-overlapping alias pair {hit}")
for e in examples:
    print(e)
