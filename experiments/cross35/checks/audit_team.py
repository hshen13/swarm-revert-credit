"""CPU-only allocation audit. Run python -I -B checks/audit_team.py.
Use the real build, request, batching, tape, seal, parser and scoring routines.
The external QA stack, model, tokenizer, checkpoints and remote files are simulated.
Synthetic answers below are tests, never experimental observations.
"""
import contextlib
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from fractions import Fraction
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEAM, QA = ROOT/'team', ROOT/'qa'
ARMS = ('S', 'F-CS', 'F-GS')
TRAINED = tuple(a + '-s' + str(s) for a in ARMS for s in (1, 2, 3))
HEADS = (*TRAINED, 'base')
CONTROL = ('empty', 'left', 'right', 'full', 'highest', 'first')
LETS = 'XYZ'
memory, requests, replies = {}, {}, {}
selected = {}
staged = set()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def digest(value):
    return sha(dump(value))


class Virtual(PurePosixPath):
    def exists(self):
        return self in memory

    def read_bytes(self):
        return memory[self]

    def open(self):
        return io.StringIO(self.read_bytes().decode())

    def glob(self, pattern):
        return [p for p in memory if p.parent == self and p.match(pattern)]


def commit(p, obj):
    assert memory.setdefault(p, dump(obj)) == dump(obj)


def write(p, obj):
    assert p not in memory
    memory[p] = gzip.compress(dump(obj), mtime=0)


def load(p):
    return json.loads(gzip.decompress(memory[p]))


def module(name, **attrs):
    m = sys.modules[name] = ModuleType(name)
    vars(m).update(attrs)
    return m


@dataclass(frozen=True)
class Request:
    problem: str
    episode: str
    action: str
    text: str
    seed: int
    cap: int
    adapter: bool
    system: str
    temperature: float
    thinking: bool = False


def fields(text, key):
    return re.search(r'^' + key + r': ([^.]+)\.$', text, flags=re.M).group(1)


def prompt_ids(tok, text, thinking, system):
    assert not thinking
    return list((system + '\n' + text).encode())


def simulate(h, q):
    """Pure function of visible text and head. Never receives a label, id or role index."""
    k = int(digest((h, q.text)), 16)
    if q.action == 'select':
        return ('X', ' Y\n', ' Z', 'x', 'X!', 'X', 'Y', 'Z', ' ')[k % 9], None
    stock = list(map(int, re.findall(r'\d+', fields(q.text, 'Stock'))))
    if k % 13 == 0:
        return 'ANSWER: 0 1 1\nno more', None
    if k % 13 == 1:
        return 'ANSWER: 99 0 0', [99, 0, 0]
    d = [(k >> (8*j + 11)) % (n + 1) for j, n in enumerate(stock)]
    return 'working\nANSWER: ' + ' '.join(map(str, d)), d


class Engine:
    head = None

    def generate(self, batch):
        assert 0 < len(batch) <= 48
        out = []
        for q in batch:
            h = self.head
            assert h in HEADS and q.action in ('select', 'allocate')
            assert q.cap == (8 if q.action == 'select' else 192)
            assert q.seed == 20261126 and q.temperature == 0.0 and not q.thinking
            assert q.adapter == (h != 'base')
            assert q.problem == q.action + q.episode and q.episode == digest([q.action, q.text])
            assert q.system == 'You are a participant in a cooperative allocation task. Follow the requested format.'
            key = h, digest(asdict(q))
            assert key not in requests, 'duplicate generation for one head and request'
            requests[key] = q
            text, expected = simulate(h, q)
            if q.action == 'select':
                obs = (h, fields(q.text, 'Stock'), fields(q.text, 'Your private points per unit'))
                assert obs not in selected
                selected[obs] = text.strip()
            cut = int(digest(key), 16) % 11 == 0
            ids = list(text.encode())
            if cut:
                ids += [0] * (q.cap-len(ids))
            prompt = prompt_ids(None, q.text, False, q.system)
            c = dict(asdict(q), text=text, completion_ids=ids, completion_tokens=len(ids),
                     completion_sha256=digest(ids), finish='length' if cut else 'stop',
                     cached_prompt_tokens=0, prompt_tokens=len(prompt), prompt_sha256=digest(prompt))
            replies[key] = c, expected
            out.append(c)
        return out


@contextlib.contextmanager
def route(engine, h):
    assert engine.head is None
    engine.head = h
    try:
        yield
    finally:
        engine.head = None


def setup():
    sys.path.insert(0, str(QA))
    import parse_split
    import score_team
    module('relay', readout=SimpleNamespace(TRAINED=TRAINED))
    module('run_eval', serial_metadata=lambda c: c)
    module('clean_io', sha=lambda p: sha(memory[p]), digest=digest, commit=commit,
           read=lambda p: json.loads(memory[p]), lines=lambda p: map(json.loads, memory[p].splitlines()),
           checkpoint_digest=None)
    module('swarm')
    module('swarm.ours_a13_relay', run_batch=None)
    module('swarm.ours_v3', check_answer=None)
    module('swarm.engine', Request=Request)
    module('swarm.runtime', prompt_ids=prompt_ids)
    tok = SimpleNamespace(decode=lambda ids, **kw: bytes(ids).rstrip(b'\0').decode())
    module('verify_runs', tokenizer_setup=lambda: (tok, set()))
    import run
    run.D = Virtual('/qa')
    run.route, run.guard = route, lambda: None
    run.write, run.load = write, load
    run.check = lambda: commit(run.OUT/'plan.json', {'mock': True})

    def gpu(mode, fn):
        commit(run.OUT/'stack.json', {'mock': True})
        fn(Engine())
        commit(run.OUT/(mode+'.json'), {'mock': True})

    run.gpu = gpu
    import allocation
    manifest = (QA/'team.sha256').read_bytes()
    memory[run.D/'team.sha256'] = manifest
    for line in manifest.decode().splitlines():
        pin, name = line.split()
        if name.startswith('allocation/data/'):
            assert name in {'allocation/data/' + s + '.jsonl' for s in ['A', 'B', 'public']}
            path = TEAM/'data'/Path(name).name
        else:
            assert name in {'allocation.py', 'parse_split.py', 'TEAM.md', 'team.sh'}
            path = QA/name
        assert sha(path.read_bytes()) == pin, name
        memory[run.D/name] = path.read_bytes()
        staged.add(name)
    assert len(staged) == 7
    return allocation, parse_split, score_team


def rejected(call):
    try:
        call()
    except (AssertionError, ValueError, KeyError):
        return True
    return False


def inference(a):
    # No files on disk are needed inside this scope, including the evaluation labels.
    active = [True]

    def deny_disk(event, args):
        if active[0] and event == 'open':
            raise RuntimeError('Unexpected disk access inside mocked inference: ' + str(args[0]))

    sys.addaudithook(deny_disk)
    try:
        with contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''):
            with patch.object(sys, 'argv', ['allocation.py', 'check']):
                a.main()
                p = a.T/'data/A.jsonl'
                saved = memory[p]
                first, rest = saved.split(b'\n', 1)
                row = json.loads(first)
                row['values'][0] += 1
                memory[p] = dump(row) + b'\n' + rest
                assert rejected(a.main), 'changed view passed the staged SHA check'
                memory[p] = saved
            for mode in ('gpu', 'seal'):
                with patch.object(sys, 'argv', ['allocation.py', mode]):
                    a.main()
    finally:
        active[0] = False
    rows = load(a.T/'decisions.json.gz')
    seal = json.loads(memory[a.T/'seal.json'])
    assert seal['design'] == sha(memory[a.D/'team.sha256'])
    assert seal['predictions'] == sha(memory[a.T/'decisions.json.gz'])
    assert len(selected) == len(HEADS)*256
    assert len(rows) == seal['n'] == 45*256
    return rows, seal


def parse_checks(a, parser):
    for text, expected in [('X', 0), (' Y\n', 1), ('Z', 2), ('', None), ('x', None),
                           ('X.', None), ('X Y', None), ('XYZ', None)]:
        assert a.select(text) == expected
    for text, expected in [('ANSWER: 1 2 3', [1,2,3]), ('x\n**Answer:** (1,2,3)', [1,2,3]),
                           ('', None), ('1 2 3', None), ('ANSWER: 0 -1 2', None),
                           ('ANSWER: 1 2 3\ncomment', None), ('ANSWER: 0 0 0 0', None),
                           ('ANSWER: 99 1 2', [99,1,2]), ('ANSWER: 1 2', None)]:
        assert parser.allocation(text) == expected, text
    for text in ['ANSWER: [1,,2,3)', '**answer: 1 2 3', 'ANSWER: 1 2 3]']:
        print('parser probe', repr(text), '=>', parser.allocation(text))


def vec(v):
    return ', '.join(f'{letter}={number}' for letter, number in zip(LETS, v, strict=True))


def reports(h, v, stock):
    response = selected[h, stock, vec(v)]
    return (response + '=' + str(v[LETS.index(response)])) if response in tuple(LETS) else 'unknown'


def controls(k, x, y):
    if k == 'first':
        return 'X='+str(x[0]), 'X='+str(y[0])
    if k == 'highest':
        return tuple(LETS[v.index(max(v))] + '=' + str(max(v)) for v in (x,y))
    return vec(x) if k in ('left','full') else 'unknown', vec(y) if k in ('right','full') else 'unknown'


def audit_rows(rows, labels):
    cases = defaultdict(dict)
    usages = Counter()
    sender_uses = Counter()
    failures = Counter()
    observed = Counter()
    for row in rows:
        k, h, i = row['rule'], row['h'], row['id']
        e = labels[i]
        stock = vec(e['counts'])
        x, y = e['a'], e['b']
        key = (h if k == 'own' else 'base', row['signature'])
        q = requests[key]
        assert q.action == 'allocate' and fields(q.text, 'Stock') == stock
        usages[key] += 1
        if k in CONTROL:
            assert h == 'base' and row['selected'] is None
            left, right = controls(k,x,y)
        else:
            left, right = reports(h,x,stock), reports(h,y,stock)
            n = int(left != 'unknown') + int(right != 'unknown')
            assert row['selected'] == n
            if k == 'fixed':
                for v in (x,y):
                    sender_uses[h,stock,vec(v)] += 1
                failures[2-n] += 1
            if k == 'dropA':
                left = 'unknown'
            if k == 'dropB':
                right = 'unknown'
            if k in ('dropA','dropB') and n == 2:
                observed['drop_reports_two_selected_one_visible'] += 1
        assert (fields(q.text,'A points per unit'), fields(q.text,'B points per unit')) == (left,right)
        assert q.text.count('\n') == 4
        c, d = replies[key]
        assert row['decision'] == d and 'text' not in row
        assert all(row[f] == c[f] for f in ('finish','prompt_tokens','completion_tokens'))
        legal = d is not None and all(0 <= u <= v for u,v in zip(d, e['counts']))
        achieved = 0
        if legal:
            other = [n-u for u,n in zip(d,e['counts'])]
            achieved = int(np.dot(d,x))*int(np.dot(other,y))
        optimal = int(achieved == e['product'])
        assert optimal == int(d == e['optimal'])
        observed['parse_failure' if d is None else 'out_of_stock' if not legal else 'legal'] += 1
        observed['legal_cut'] += int(legal and c['finish'] == 'length')
        observed['correct_cut'] += int(optimal and c['finish'] == 'length')
        assert i not in cases[k,h]
        cases[k,h][i] = [optimal, achieved/e['product'], int(legal), int(c['finish']=='length'),
                          c['prompt_tokens'], c['completion_tokens'], int(row['selected']==2)]
    assert len(cases) == 45 and all(set(v)==set(range(256)) for v in cases.values())
    assert len(sender_uses)==2560 and set(sender_uses.values())=={2}
    assert set(usages)=={key for key,q in requests.items() if q.action=='allocate'}
    assert all(observed[k]>0 for k in ('parse_failure','out_of_stock','correct_cut'))
    print('synthetic grading fixtures', dict(observed))
    print('fixed cells by number of failed selectors', dict(failures),
          'distinct failures', sum(k*v for k,v in failures.items())//2)
    return cases, len(usages)


def grade(g, seal, buf):
    # Only substitute the two in-memory output files. Real local scoring labels stay pinned.
    p = g.D/'decisions.json.gz'
    original_sha, original_read = g.sha, g.read
    with patch.object(g, 'sha', lambda x: sha(buf) if x == p else g.mock_stack if x==g.D/'stack.json' else original_sha(x)), \
         patch.object(g, 'read', lambda x: seal if x == g.D/'seal.json' else original_read(x)), \
         patch.object(g, 'gzip', SimpleNamespace(open=lambda x: io.BytesIO(gzip.decompress(buf)))):
        return g.grade()


def exact_flip(values):
    dist = Counter({0:1})
    for v in values:
        step = Counter()
        for partial, mult in dist.items():
            step[partial+v] += mult
            step[partial-v] += mult
        dist = step
    target = abs(sum(values))
    return Fraction(sum(n for s,n in dist.items() if abs(s)>=target),2**len(values))


def audit_scores(output, cases, unique):
    summaries = output['scores']
    assert len(summaries) == 21 and sum(r['total'] for r in summaries)==11520
    assert output['distinct_allocator_calls']==unique
    scores = {}
    for rec in summaries:
        k, a = rec['rule'], rec['arm']
        heads = ['base'] if a=='base' else [a+'-s'+str(j) for j in (1,2,3)]
        obs = [[cases[k,h][i] for i in range(256)] for h in heads]
        flat = [t for seed in obs for t in seed]
        assert rec['total']==len(flat) and rec['correct']==sum(t[0] for t in flat)
        assert rec['by_seed']==[sum(t[0] for t in seed) for seed in obs]
        for ix,key in enumerate(('em','relative_product','valid','trunc','prompt','completion','both_valid_senders')):
            if ix==6 and k not in ('fixed','own'):
                assert rec[key] is None
                continue
            avg = sum(t[ix] for t in flat)/len(flat) * (1 if ix in (4,5) else 100)
            assert abs(rec[key]-avg)<1e-9
        scores[k,a] = [sum(seed[i][0] for seed in obs)*3//len(obs) for i in range(256)]
    assert len(scores)==21
    return scores


def audit_tests(output, scores, labels):
    expected = {((rule,a),(rule,b)) for rule in ('own','fixed')
                for a,b in [('S','F-CS'),('S','F-GS'),('F-CS','F-GS')]}
    expected |= {(('fixed',a),(rule,a)) for a in (*ARMS,'base') for rule in ('dropA','dropB')}
    for kind, n in [('block',64),('counts',20)]:
        groups = defaultdict(list)
        for i in range(256):
            groups[str(labels[i][kind])].append(i)
        assert len(groups)==n
        if kind=='block':
            assert {len(g) for g in groups.values()} == {4}
        draws = np.random.default_rng(20261221).integers(n, size=(10000,n), dtype=np.int64)
        den = np.array(list(map(len,groups.values())))[draws].sum(axis=1)
        tests = output[kind]
        assert len(tests)==14 and {(t['left'],t['right']) for t in tests}==expected
        ps = []
        for t in tests:
            left, right = scores[t['left']], scores[t['right']]
            totals = [sum(left[i]-right[i] for i in ids) for ids in groups.values()]
            assert totals==t['sums'] and abs(t['delta']-100*sum(totals)/768)<1e-10
            p = exact_flip(totals)
            assert float(p)==t['p']
            ps.append(p)
            vals = 100*np.array(totals)[draws].sum(axis=1)/(3*den)
            np.testing.assert_allclose(t['ci'],np.percentile(vals,[2.5,97.5]),rtol=0,atol=1e-10)
        for t,p in zip(tests,ps):
            expected_p = min(1,max((14-j)*v for j,v in enumerate(sorted(ps)) if v<=p))
            assert float(expected_p)==t['holm']
        print(kind, n, 'clusters, 14/14 exact p, Holm and bootstrap checks passed')


def probe_receipt(g, rows, seal, buf):
    assert rejected(lambda: grade(g, dict(seal, predictions='0'*64), buf))
    for mode, changed in [('missing',rows[:-1]), ('duplicate',rows[:-1]+[rows[0]]),
                          ('wrong type',[dict(rows[0],decision=[True,0,0])]+rows[1:])]:
        other = gzip.compress(dump(changed),mtime=0)
        assert rejected(lambda: grade(g,dict(seal,predictions=sha(other)),other)), mode
    for field in ('design','stack'):
        result = rejected(lambda: grade(g, dict(seal, **{field:'0'*64}),buf))
        print('grade rejects synthetic mismatch in',field,':',result)
    # Alter only the auxiliary metadata, keeping the same number of complete rows.
    for field, value in [('selected',99), ('finish','bad_finish'), ('prompt_tokens',-1)]:
        j = next(i for i,r in enumerate(rows) if r['rule']=='own' and
                 sum(x['signature']==r['signature'] and x['h']==r['h'] and x['rule']=='own' for x in rows)==1)
        other = list(rows)
        other[j] = dict(rows[j], **{field:value})
        raw = gzip.compress(dump(other),mtime=0)
        result = rejected(lambda: grade(g,dict(seal,predictions=sha(raw)),raw))
        print('grade rejects synthetic',field,value,':',result)


def main():
    assert __debug__
    a, parser, g = setup()
    parse_checks(a, parser)
    rows, seal = inference(a)
    g.mock_stack=sha(memory[a.OUT/'stack.json'])
    print('No disk opens in simulated inference. Staged-view hash mutation rejected.')
    # Only after inference, independently reconstruct and inspect the local labels.
    builder = runpy.run_path(str(TEAM/'build.py'))
    built = builder['build']((TEAM/'selfplay.txt').read_bytes())
    assert len(built)==5 and all((TEAM/name).read_bytes()==v for name,v in built.items())
    test = runpy.run_path(str(TEAM/'test_team.py'))['TeamTests']
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(test))
    assert result.wasSuccessful()
    labels = {e['id']: e for e in map(json.loads,built['sealed/labels.jsonl'].splitlines())}
    cases, unique = audit_rows(rows, labels)
    buf = memory[a.T/'decisions.json.gz']
    output = grade(g,seal,buf)
    scores = audit_scores(output,cases,unique)
    print('45 x 256 synthetic cells, 21 aggregate rows, 2,560 selection and',unique,'allocator calls')
    audit_tests(output,scores,labels)
    probe_receipt(g,rows,seal,buf)
    print('CPU simulation finished. No remote, real GPU or tokenizer execution.')


if __name__=='__main__':
    main()
