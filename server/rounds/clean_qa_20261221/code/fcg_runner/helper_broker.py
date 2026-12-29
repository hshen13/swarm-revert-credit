"""Bounded concurrent candidate helpers; all network activity stays in the parent.

One broker belongs to one fresh confined execution. Persisted batches must never
be replayed: the enclosing execution stage requires reconciliation on interruption.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
import fcntl
import math
from pathlib import Path
import threading
import time

from .local_chat import LocalChatSession, PendingRequest, RecordedFailure, _load, _save, digest
from .runner import ChatBroker


from .deadline import bounded_seconds


class HelperBroker(ChatBroker):
    protocol = 'metan_helpers_v1'

    def __init__(self, directory, *, execution_id, session_kwargs, max_calls=128,
                 max_total_tokens=65536, max_batch=64, max_concurrent=10):
        if not isinstance(execution_id, str) or not 1 <= len(execution_id.encode()) <= 256:
            raise ValueError('bounded execution identity required')
        if any(type(v) is not int or v <= 0 for v in
               (max_calls, max_total_tokens, max_batch, max_concurrent)) or max_concurrent > 128:
            raise ValueError('bounded helper policy required')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._guard = (self.directory/'writer.lock').open('a+b')
        try:
            fcntl.flock(self._guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (self.directory/'broker.json').exists():
                raise ValueError('helper execution already exists; reconciliation required')
            self.session_kwargs = deepcopy(session_kwargs)
            # Reuse the trusted transport validation, without making any request.
            with LocalChatSession(self.directory/'policy', **self.session_kwargs) as policy:
                session_config = deepcopy(policy.config)
                self.context_budget = policy.context_budget
            self.cpu_mock = session_config['cpu_mock']
            self.config = dict(schema=1, execution_id=execution_id, session=session_config,
                max_calls=max_calls, max_total_tokens=max_total_tokens, max_batch=max_batch,
                max_concurrent=max_concurrent, protocol=self.protocol,
                source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
            self._digest = digest(self.config)
            self._kwargs_digest = digest(self.session_kwargs)
            self._owner = threading.get_ident()
            self._busy = self._poisoned = False
            self.records, self.batches = [], []
            self.reserved_calls = self.reserved_tokens = 0
            self._seeds = set()
            self._commit()
        except BaseException:
            self._guard.close()
            raise

    def close(self):
        self._guard.close()

    def completed_snapshot(self):
        """Prove settlement from durable state before the enclosing stage commits.

        The runner catches broker exceptions to stop the child. That alone does
        not prove that all reserved requests have a durable final disposition.
        """
        if self._guard.closed or self._busy or threading.get_ident() != self._owner:
            raise RuntimeError('one open idle helper owner required')
        if self._poisoned:
            raise PendingRequest('helper journal requires reconciliation')
        snapshot = _load(self.directory/'broker.json')
        expected = dict(config=self.config, records=self.records, batches=self.batches,
                        reserved_calls=self.reserved_calls, reserved_tokens=self.reserved_tokens)
        if digest(self.config) != self._digest or snapshot != expected:
            raise PendingRequest('helper durable state mismatch')
        if any(b['status'] == 'pending' for b in snapshot['batches']):
            raise PendingRequest('helper batch requires reconciliation')
        ids = [i for b in snapshot['batches'] for i in b['call_ids']]
        if ids != [r['call_id'] for r in snapshot['records']]:
            raise PendingRequest('helper reservation lacks settled members')
        for row in snapshot['records']:
            if row['status'] == 'pending':
                raise PendingRequest('helper member requires reconciliation')
            if row['forwarded']:
                path = self.directory/('member_'+str(row['attempt']))/('request_'+digest(row['call_id'])+'.json')
                if _load(path) != row['request_record']:
                    raise PendingRequest('helper member durable state mismatch')
        return deepcopy(snapshot)

    def cost(self):
        """Sequential batch time, with overlapping member durations separate."""
        from .runner import broker_cost
        summary = broker_cost(self.records)
        summary['member_elapsed_seconds_sum'] = summary.pop('wall_seconds')
        summary['wall_seconds'] = (sum(b['wall_seconds'] for b in self.batches)
            if all(b['wall_seconds'] is not None for b in self.batches) else None)
        summary['time_basis'] = 'sequential batch wall time; member elapsed times overlap'
        summary['batches'] = len(self.batches)
        if self.config['session']['inference_stack'].get('client_max_concurrent'):
            summary.update(helper_batch_cost(self.records))
        return summary

    def _commit(self):
        _save(self.directory/'broker.json', dict(config=self.config, records=self.records,
            batches=self.batches, reserved_calls=self.reserved_calls,
            reserved_tokens=self.reserved_tokens))

    def _validate(self, request):
        if not isinstance(request, dict) or set(request) != {'op', 'prompts', 'temperature', 'max_tokens', 'max_concurrent'}:
            raise ValueError('helper schema required')
        op, prompts = request['op'], request['prompts']
        if op not in ('llm', 'llm_batch') or not isinstance(prompts, list):
            raise ValueError('helper operation and prompt list required')
        if len(prompts) > self.config['max_batch'] or (op == 'llm' and len(prompts) != 1):
            raise ValueError('batch size exceeded')
        if any(not isinstance(p, str) for p in prompts):
            raise ValueError('text prompts required')
        t, n, concurrency = request['temperature'], request['max_tokens'], request['max_concurrent']
        if type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t <= 2:
            raise ValueError('bounded temperature required')
        if type(n) is not int or not 1 <= n <= self.config['session']['max_tokens']:
            raise ValueError('completion cap exceeded')
        if type(concurrency) is not int or not 1 <= concurrency <= self.config['max_concurrent']:
            raise ValueError('concurrency cap exceeded')
        if self.reserved_calls+len(prompts) > self.config['max_calls']:
            raise ValueError('helper call cap exceeded')
        if self.reserved_tokens+n*len(prompts) > self.config['max_total_tokens']:
            raise ValueError('helper completion reservation exceeded')
        # Validate every member before reserving or sending ANY member.
        policy = self.config['session']
        ids, seeds = [], []
        for offset, prompt in enumerate(prompts):
            call_id = self.config['execution_id']+'/helper/'+str(self.reserved_calls+offset)
            seed = int(digest([policy['run_seed'], call_id])[:8], 16) % 2**31
            if seed in self._seeds or seed in seeds:
                raise ValueError('helper seed collision')
            payload = dict(model=policy['model'], messages=[{'role':'user', 'content':prompt}],
                temperature=t, max_tokens=n, seed=seed, stream=False,
                chat_template_kwargs=policy['chat_template_kwargs'])
            from .local_chat import encoded
            if len(encoded(payload)) > policy['max_request_bytes']:
                raise ValueError('helper request byte cap exceeded')
            if self.context_budget is not None:
                self.context_budget.check(payload)
            elif not self.cpu_mock:
                raise ValueError('live helper dispatch requires a tokenizer context policy')
            ids.append(call_id); seeds.append(seed)
        return ids, seeds

    def __call__(self, request, remaining_seconds):
        if self._guard.closed or self._busy or self._poisoned or threading.get_ident() != self._owner:
            raise RuntimeError('one fresh serial helper owner required')
        if digest(self.config) != self._digest or digest(self.session_kwargs) != self._kwargs_digest:
            raise ValueError('helper configuration mutated')
        if type(remaining_seconds) not in (int, float) or not math.isfinite(remaining_seconds) or remaining_seconds <= 0:
            raise TimeoutError('helper execution deadline exhausted')
        ids, seeds = self._validate(request)
        # A16 changes transport scheduling only. Keep the model's requested
        # helper arguments in the journal and preserve ordered replies.
        concurrent = self.config['session']['inference_stack'].get('client_max_concurrent')
        concurrency = self.config['max_concurrent'] if concurrent else request['max_concurrent']
        remaining_seconds = bounded_seconds(remaining_seconds)
        start = time.monotonic()
        deadline = start + remaining_seconds
        batch = dict(index=len(self.batches), request=deepcopy(request), call_ids=ids,
            seeds=seeds, status='pending', wall_seconds=None,
            gpu_seconds=0 if self.cpu_mock else None,
            time_basis='batch wall time; member elapsed times overlap')
        if concurrent:
            batch['actual_max_concurrent'] = concurrency
        self.batches.append(batch)
        self.reserved_calls += len(ids)
        self.reserved_tokens += len(ids)*request['max_tokens']
        self._seeds.update(seeds)
        self._busy = self._poisoned = True
        try:
            self._commit()  # Fail closed before any network activity.
        except BaseException:
            self._busy = False
            raise
        cancel = threading.Event()
        records = [None]*len(ids)

        def one(index):
            call_id = ids[index]
            record = dict(attempt=self.reserved_calls-len(ids)+index, call_id=call_id,
                seed=seeds[index], status='not_sent', forwarded=False, usage=None,
                prompt_tokens=None, completion_tokens=None, gpu_seconds=0,
                cpu_mock=self.cpu_mock, wall_seconds=0, request_record=None)
            member_start = time.monotonic()
            if cancel.is_set() or time.monotonic() >= deadline:
                return record
            session = None
            try:
                session = LocalChatSession(self.directory/('member_'+str(record['attempt'])), **self.session_kwargs)
                session.request(call_id, role='helper',
                    messages=[{'role':'user','content':request['prompts'][index]}],
                    temperature=request['temperature'], max_tokens=request['max_tokens'],
                    deadline=deadline, cancel_event=cancel)
            except Exception as error:
                record['error_type'] = type(error).__name__
            finally:
                if session is not None:
                    # A completion write can fail after mutating in-memory
                    # state. Only the durable journal proves completion.
                    path = session._path(call_id)
                    row = _load(path) if path.exists() else None
                    if row is not None:
                        record.update(status=row['status'], forwarded=True, request_record=deepcopy(row),
                            prompt_tokens=row['prompt_tokens'], completion_tokens=row['completion_tokens'],
                            usage={k:row[k] for k in ('prompt_tokens','completion_tokens')},
                            content=row.get('content'))
                    session.close()
                record['wall_seconds'] = time.monotonic()-member_start
                record['gpu_seconds'] = 0 if self.cpu_mock or not record['forwarded'] else None
            if record['status'] != 'ok':
                cancel.set()
            return record

        try:
            # Submit at most one concurrency window, then stop admitting new
            # requests as soon as any sibling fails. Running sockets are closed
            # by the transport's cancellation watchdog; all workers settle here.
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                pending, next_index = {}, 0
                while next_index < len(ids) or pending:
                    while (not cancel.is_set() and next_index < len(ids)
                           and len(pending) < concurrency):
                        pending[pool.submit(one, next_index)] = next_index
                        next_index += 1
                    if not pending:
                        break
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        index = pending.pop(future)
                        records[index] = future.result()
                    if cancel.is_set():
                        # Drain existing requests, but do not dispatch more.
                        next_index = len(ids)
            for index, record in enumerate(records):
                if record is None:
                    records[index] = one(index)  # cancellation/deadline: no HTTP
            self.records.extend(records)
            uncertain = any(r['status']=='pending' for r in records)
            batch.update(status='pending' if uncertain else
                         'ok' if all(r['status']=='ok' for r in records) else 'failed',
                         wall_seconds=time.monotonic()-start)
            if concurrent and not uncertain:
                forwarded = [r for r in records if r['forwarded']]
                batch['gpu_seconds'] = 0 if self.cpu_mock else batch['wall_seconds']
                for position, record in enumerate(forwarded):
                    metadata = dict(id=digest([r['call_id'] for r in forwarded]),
                        size=len(forwarded), position=position, max_concurrent=concurrency,
                        wall_seconds=batch['wall_seconds'])
                    record.update(helper_batch=metadata,
                        gpu_seconds=0 if self.cpu_mock else batch['wall_seconds']/len(forwarded))
                    row = record['request_record']
                    row.update(helper_batch=metadata, gpu_seconds=record['gpu_seconds'],
                        gpu_time_basis='exclusive-lock helper batch elapsed divided by dispatched requests')
                    _save(self.directory/('member_'+str(record['attempt']))/
                          ('request_'+digest(record['call_id'])+'.json'), row)
            self._commit()
            self._poisoned = uncertain
        finally:
            cancel.set()
            self._busy = False
        if batch['status'] == 'pending':
            raise PendingRequest('uncertain helper completion; reconciliation required')
        if batch['status'] != 'ok':
            raise RecordedFailure('helper batch failed; retained sibling usage')
        contents = [r['content'] for r in records]
        return {'content':contents[0]} if request['op']=='llm' else {'contents':contents}


def helper_batch_cost(records):
    """Validate rolling helper batches; report time separately from owner intervals."""
    groups = {}
    for row in records:
        if row['forwarded']:
            if 'helper_batch' not in row:
                return dict(request_batch_wall_seconds=None, request_batch_gpu_seconds=None)
            groups.setdefault(row['helper_batch']['id'], []).append(row)
    wall = gpu = 0
    for identity, rows in groups.items():
        rows.sort(key=lambda r: r['helper_batch']['position'])
        batch = rows[0]['helper_batch']
        if (identity != digest([r['call_id'] for r in rows]) or batch['size'] != len(rows)
                or not math.isfinite(batch['wall_seconds']) or batch['wall_seconds'] < 0):
            raise ValueError('invalid helper batch')
        for i, row in enumerate(rows):
            expected = 0 if row['cpu_mock'] else batch['wall_seconds']/len(rows)
            if (row['helper_batch'] != dict(batch, position=i) or
                    not math.isclose(row['gpu_seconds'], expected, abs_tol=1e-9) or
                    row['request_record']['helper_batch'] != row['helper_batch'] or
                    row['request_record']['gpu_seconds'] != row['gpu_seconds']):
                raise ValueError('helper batch cost mismatch')
            gpu += row['gpu_seconds']
        wall += batch['wall_seconds']
    return dict(request_batch_wall_seconds=wall, request_batch_gpu_seconds=gpu)
