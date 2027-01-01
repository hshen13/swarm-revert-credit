"""Frozen MuSiQue inventory. Run from the original intervention relay runtime.
No answers, outcomes, adapter names or support labels enter a model request.
"""
from dataclasses import asdict
from pathlib import Path
import sys

from select46 import ARMS, CAPS, RULES, views
sys.path.insert(0, str(Path.cwd()))
from relay import readout as r
from clean_io import check, checkpoint_digest, digest, predictions, read, sha

D = Path(__file__).resolve().parent
GATE = r.ROOT.parent / 'gate'
SEEDS = (1, 2, 3)
GATE_SEAL = '068196e57cf5e450a6e9a3a9cec1231d8cb8e5bcbb40cce8710c8a47851b0ea1'
# From the independently published gate closure check. These generated
# manifests bind the plans, including adapter digests, and 300 trial files each.
GATE_GENERATED = {
    'F-GP-s1': '0c91392cc6c37f0179c2cf05da424446762ca770d1c3eb8024bdd8e0eba379cd',
    'F-GP-s2': '1a2aaec155439275fb4876111640bb39e9abc1b19d4907570bb2d87ba873db42',
    'F-GP-s3': '9d4ffaf9db906972ac96a50546a3d97ea0b16f9255800265e1773cb7e6e9090c',
}
HEADS = (*r.ARMS, *GATE_GENERATED)
LENGTHS = '24b070a805289c6b48837dc52bbf3a5460c87ca9054ac52d4e69f5a9efd20821'
BASE_LENGTHS = '3f9e231db50cb13907d894b45cf7ea45283fb97a52af6a2d8afcbabfb9c647dd'
CLUSTERS = '10c075662e200426e36036a3090c397b5484aa7bb2361d712096ed7146c7fc53'


def head_id(arm, seed):
    return ('F-GP' if arm == 'Posted' else arm) + '-s' + str(seed)


def checkpoint(head):
    if head in GATE_GENERATED:
        return GATE / 'adapters/clean_train' / head / 'update_8'
    return r.checkpoint(head)


def load_boards():
    from swarm.runtime import MODEL_CATALOG, SEED
    check(__debug__ and SEED == 20261126 and MODEL_CATALOG[r.BASE]['revision'] == r.REV,
          'unexpected runtime or model')
    check(sha(D/'clusters.json') == CLUSTERS, 'support grouping drift')
    items, episodes, boards, checkpoints = r.read_sources()
    exports = {h:p[1] for h,p in r.PINS.items()}
    control = read(r.OLD/'results/eval/F-GS-s1/plan.json')
    check(sha(GATE/'results/blind_receipt.json') == GATE_SEAL, 'Posted seal drift')
    seal = read(GATE/'results/blind_receipt.json')
    check(seal['held_labels_opened'] is False and seal['verified_rows'] == 900,
          'unsealed Posted inventory')
    for h, expected in GATE_GENERATED.items():
        src = GATE/'results/eval'/h
        check(sha(src/'generated.json') == expected == seal['runs'][h]['manifest_sha256'],
              'unknown Posted manifest')
        plan, rows = predictions(src)
        adapter = checkpoint_digest(checkpoint(h))
        check(plan['arm'] == h and plan['adapter'] == adapter, 'Posted checkpoint drift')
        for field in ('role','model','revision','ids','mode','thinking','cap','batch_size',
                      'split_sha256','inputs_sha256','source_sha256','driver_sha256','io_sha256'):
            check(plan[field] == control[field], 'Posted mismatch in ' + field)
        check(sha(src/'generated.json') == expected, 'Posted manifest changed')
        files = sorted((src/'sessions').glob('*.json'))
        hashes = {read(f)['export']['adapter_model.safetensors'] for f in files}
        check(len(hashes) == 1, 'no unique historical serving export')
        exports[h] = hashes.pop()
        checkpoints[h] = adapter
        states = []
        for q, episode, row in zip(items, episodes, rows, strict=True):
            check(row['problem'] == q.id and row['episode'] == episode and row['width'] == 16,
                  'Posted row alignment')
            waves = row['waves']
            first, final = waves[0]['board'], waves[-1]['board']
            check(waves[0]['wave'] == 1 and waves[0]['board_before'] == []
                  and first == [c for c in final if c['wave'] == 1], 'Posted trajectory drift')
            states.append(tuple([{k:c[k] for k in ('key','value','sentence')} for c in board]
                                for board in (first, final)))
        boards[h] = states
    check(set(boards) == set(checkpoints) == set(exports) == set(HEADS), 'incomplete inventory')
    check(all(first == final[:len(first)] for bb in boards.values() for first, final in bb),
          'first board must be a prefix of the final board')
    lengths = lambda h: [len(b[1]) for b in boards[h]]
    grid = [[lengths(head_id(a,s)) for s in SEEDS] for a in ARMS]
    check(digest(grid) == LENGTHS and digest(lengths('base')) == BASE_LENGTHS,
          'lengths differ from independent historical observations')
    source = {h:p[0] for h,p in r.PINS.items()} | GATE_GENERATED
    provenance = dict(source=source, gate_seal=GATE_SEAL, source_exports=exports,
                      inputs=r.INPUT_SHA, split=r.SPLIT_SHA, lengths=LENGTHS, base_lengths=BASE_LENGTHS,
                      clusters=CLUSTERS, model=r.BASE, revision=r.REV,
                      relay=sha(r.ROOT/'freeze.sha256'))
    return items, episodes, boards, checkpoints, provenance


def base_inventory():
    """Order and prompt keys are identical for the two readout model families."""
    items, episodes, boards, checkpoints, provenance = load_boards()
    slots, bank, sizes = [], {}, []
    for i, q in enumerate(items):
        for seed in SEEDS:
            full = [boards[head_id(a, seed)][i][1] for a in ARMS]
            sizes.append(min(map(len, full)))
            for rule, k, keeps in views(q.question, full, i, seed):
                for arm, b, indices in zip(ARMS, full, keeps, strict=True):
                    req = r.make_request(q, episodes[i], [b[j] for j in indices], 'base')
                    check(req.adapter is False, 'unexpected adapter in base readout')
                    key = digest(asdict(req))
                    check(bank.setdefault(key,req) == req, 'ambiguous base key')
                    meta = dict(arm=arm, seed=seed, item=i, rule=rule, k=k,
                                cards=len(indices), available=len(b))
                    slots.append((meta, key, indices))
    check(len(slots) == 64800 and len(sizes) == 900 and sizes.count(0) == 27
          and sum(sizes) == 4203, 'wrong inventory size')
    limits = {str(k):sum(min(k,n) for n in sizes) for k in CAPS}
    check(list(limits.values()) == [873,1666,2837,3915], 'unexpected match totals')
    provenance.update(visible=limits, filled={str(k):sum(n>=k for n in sizes) for k in CAPS},
                      empty=sizes.count(0), arms=list(ARMS), caps=list(CAPS), rules=list(RULES))
    return items, episodes, boards, checkpoints, provenance, slots, bank
