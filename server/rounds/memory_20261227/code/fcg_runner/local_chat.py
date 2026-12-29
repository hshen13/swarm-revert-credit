"""Durable serial requests to one locally served model, owned by a GPU job.

No SDK, credentials, environment proxies, redirects, automatic retries, or
model-controlled destination. CPU tests opt into a clearly marked mock mode.
"""
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import tempfile
import socket
import threading
import time


from .deadline import effective_deadline, check as check_deadline


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def _save(path, value):
    """Atomic, checksummed and fsynced before any dependent network operation."""
    payload = encoded({'payload': value, 'sha256': digest(value)}) + b'\n'
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _load(path):
    envelope = json.loads(path.read_bytes())
    if set(envelope) != {'payload', 'sha256'} or digest(envelope['payload']) != envelope['sha256']:
        raise ValueError('journal checksum mismatch')
    return envelope['payload']


class PendingRequest(RuntimeError):
    """Remote execution may have happened; automatic reissue is forbidden."""


class RecordedFailure(RuntimeError):
    """The persisted failed request must not be retried under the same ID."""


class LocalChatSession:
    def __init__(self, directory, *, port, model, revision, inference_stack,
                 run_seed, max_tokens=4096, max_calls=500, timeout=45,
                 max_request_bytes=262144, max_response_bytes=1048576,
                 chat_template_kwargs=None, cpu_mock=False, gpu_lock_path=None,
                 gpu_lock_fd=9, context_policy=None, screen_request=False, answer_logprobs=None, answer_labels=()):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError('invalid loopback port')
        if any(not isinstance(v, str) or not v for v in (model, revision)):
            raise ValueError('model and pinned revision required')
        if not isinstance(inference_stack, dict) or not inference_stack:
            raise ValueError('explicit inference stack required')
        if type(run_seed) is not int or not 0 <= run_seed < 2**31:
            raise ValueError('31-bit run seed required')
        if any(type(v) is not int or v <= 0 for v in
               (max_tokens, max_calls, max_request_bytes, max_response_bytes)):
            raise ValueError('positive integer limits required')
        if (type(timeout) not in (int, float) or not math.isfinite(timeout)
                or not 0 < timeout <= (1500 if screen_request else 120)):
            raise ValueError('bounded timeout required')
        if type(cpu_mock) is not bool or type(gpu_lock_fd) is not int or gpu_lock_fd < 0:
            raise ValueError('invalid trusted execution policy')
        if answer_logprobs not in (None, 'marked', 'code', 'response'):
            raise ValueError('unknown answer log-probability policy')
        if not isinstance(answer_labels, (tuple, list)) or not all(
                isinstance(label, str) and label.strip() for label in answer_labels):
            raise ValueError('invalid answer label vocabulary')
        if answer_labels and answer_logprobs is None:
            raise ValueError('answer labels require log-probability recording')
        if chat_template_kwargs is None:
            chat_template_kwargs = {'enable_thinking': False}
        if (not isinstance(chat_template_kwargs, dict) or
                any(k != 'enable_thinking' or type(v) is not bool for k, v in chat_template_kwargs.items())):
            raise ValueError('only a frozen thinking switch is supported')
        if not cpu_mock and gpu_lock_path is None:
            raise ValueError('live requests require an inherited GPU-lock path')
        self.context_budget = None
        if context_policy is not None:
            from .context_budget import ContextBudget
            self.context_budget = ContextBudget(context_policy)
            if context_policy['model'] != model or context_policy['revision'] != revision:
                raise ValueError('tokenizer identity differs from session')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._guard = (self.directory/'writer.lock').open('a+b')
        try:
            fcntl.flock(self._guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self._guard.close()
            raise
        self._busy = False
        self._owner_thread = threading.get_ident()
        self.config = dict(schema=1, port=port, model=model, revision=revision,
            inference_stack=deepcopy(inference_stack), run_seed=run_seed,
            max_tokens=max_tokens, max_calls=max_calls, timeout=timeout,
            max_request_bytes=max_request_bytes, max_response_bytes=max_response_bytes,
            chat_template_kwargs=deepcopy(chat_template_kwargs), cpu_mock=cpu_mock,
            gpu_lock_path=None if gpu_lock_path is None else str(Path(gpu_lock_path).resolve()),
            gpu_lock_fd=gpu_lock_fd, context_policy=deepcopy(context_policy),
            transport_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if screen_request:
            self.config['screen_request'] = True
        if answer_logprobs is not None:
            self.config.update(answer_logprobs=answer_logprobs, answer_labels=list(answer_labels))
        try:
            path = self.directory/'session.json'
            if path.exists():
                if _load(path) != self.config:
                    raise ValueError('session configuration or source changed')
            else:
                if list(self.directory.glob('request_*.json')):
                    raise ValueError('orphan request journal')
                _save(path, self.config)
            self._config_digest = digest(self.config)
            self.records = {}
            seeds = set()
            for path in sorted(self.directory.glob('request_*.json')):
                row = _load(path)
                if row['session_sha256'] != digest(self.config) or self._path(row['call_id']) != path:
                    raise ValueError('request session mismatch')
                if row['seed'] != self.seed(row['call_id']) or row['seed'] in seeds:
                    raise ValueError('seed collision or altered seed')
                seeds.add(row['seed'])
                if row['status'] not in ('pending', 'ok', 'failed'):
                    raise ValueError('unknown journal status')
                self.records[row['call_id']] = row
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self._guard.closed:
            self._guard.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _path(self, call_id):
        return self.directory/('request_'+digest(call_id)+'.json')

    def seed(self, call_id):
        if not isinstance(call_id, str) or not 1 <= len(call_id.encode()) <= 512:
            raise ValueError('bounded stable stage/repeat identity required')
        return int(digest([self.config['run_seed'], call_id])[:8], 16) % (2**31)

    def bind(self, call_id, *, role):
        if role not in ('proposal', 'solver', 'helper'):
            raise ValueError('explicit model role required')
        return BoundCompletion(self, call_id, role)

    def _check_lock(self):
        if self.config['cpu_mock']:
            return
        fd = self.config['gpu_lock_fd']
        actual = os.fstat(fd)
        expected = os.stat(self.config['gpu_lock_path'])
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            raise RuntimeError('GPU-lock descriptor does not match configured lock')
        info = (Path(os.sep)/'proc'/'self'/'fdinfo'/str(fd)).read_text()
        if not any('FLOCK' in line and 'WRITE' in line for line in info.splitlines() if line.startswith('lock:')):
            raise RuntimeError('exclusive inherited GPU lock is not held')

    def _payload(self, call_id, messages, temperature, max_tokens, seed):
        if (not isinstance(messages, list) or not 1 <= len(messages) <= 32 or
                any(not isinstance(m, dict) or set(m) != {'role', 'content'} or
                    m['role'] not in ('system', 'user', 'assistant') or
                    not isinstance(m['content'], str) for m in messages)):
            raise ValueError('text-only chat messages required')
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError('bounded temperature required')
        limit = self.config['max_tokens'] if max_tokens is None else max_tokens
        if type(limit) is not int or not 1 <= limit <= self.config['max_tokens']:
            raise ValueError('completion cap exceeded')
        actual_seed = self.seed(call_id)
        if seed is not None and (type(seed) is not int or seed != actual_seed):
            raise ValueError('caller seed differs from bound stage seed')
        payload = dict(model=self.config['model'], messages=deepcopy(messages),
            temperature=temperature, max_tokens=limit, seed=actual_seed, stream=False,
            chat_template_kwargs=deepcopy(self.config['chat_template_kwargs']))
        if self.config.get('answer_logprobs'):
            payload.update(logprobs=True, top_logprobs=0, return_tokens_as_token_ids=True)
        if len(encoded(payload)) > self.config['max_request_bytes']:
            raise ValueError('request byte cap exceeded')
        return payload

    def request(self, call_id, *, role, messages, temperature=0, max_tokens=None, seed=None,
                deadline=None, cancel_event=None):
        if self._guard.closed or self._busy or threading.get_ident() != self._owner_thread:
            raise RuntimeError('one open serial owner is required')
        if role not in ('proposal', 'solver', 'helper'):
            raise ValueError('explicit model role required')
        if digest(self.config) != self._config_digest:
            raise ValueError('session configuration mutated')
        if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
            raise ValueError('finite trusted monotonic deadline required')
        payload = self._payload(call_id, messages, temperature, max_tokens, seed)
        previous = self.records.get(call_id)
        if previous is not None:
            if previous['request'] != payload or previous['role'] != role:
                raise ValueError('logical request changed on recovery')
            if previous['status'] == 'pending':
                raise PendingRequest(call_id)
            if previous['status'] == 'failed':
                raise RecordedFailure(call_id)
            return deepcopy(previous)
        if any(r['status'] == 'pending' for r in self.records.values()):
            raise PendingRequest('unreconciled request in session')
        if len(self.records) >= self.config['max_calls']:
            raise ValueError('session request cap exceeded')
        if any(r['seed'] == payload['seed'] for r in self.records.values()):
            raise ValueError('seed collision; change the run seed before starting')
        check_deadline()
        deadline = effective_deadline(deadline)
        if (deadline is not None and deadline <= time.monotonic()) or (cancel_event is not None and cancel_event.is_set()):
            raise TimeoutError('request cancelled before dispatch')
        self._check_lock()  # Reject outside the owned lock before persisting/dispatch.
        if self.context_budget is None and not self.config['cpu_mock']:
            raise ValueError('live dispatch requires a qualified tokenizer context policy')
        context = None if self.context_budget is None else self.context_budget.check(payload)
        row = dict(call_id=call_id, role=role, session_sha256=digest(self.config),
            context_budget=context,
            request=payload, seed=payload['seed'], status='pending',
            utc=datetime.now(timezone.utc).isoformat(), cpu_mock=self.config['cpu_mock'],
            inference_stack=deepcopy(self.config['inference_stack']),
            model=self.config['model'], revision=self.config['revision'],
            roles={'proposer':self.config['model'], 'target':self.config['model'], 'predictor':None},
            prompt_tokens=None, completion_tokens=None, total_tokens=None,
            response=None, http_status=None, wall_seconds=None, gpu_seconds=None,
            gpu_time_basis=('overlapping helper request; owning job must allocate GPU time'
                if role == 'helper' else 'exclusive lock elapsed for a serial request; not kernel time'))
        _save(self._path(call_id), row)
        self.records[call_id] = row
        self._busy = True
        start = time.monotonic()
        connection = watchdog = None
        settled = threading.Event()
        try:
            deadline = min(start + self.config['timeout'], deadline or float('inf'))
            def remaining():
                if cancel_event is not None and cancel_event.is_set():
                    raise TimeoutError('request cancelled')
                value = deadline-time.monotonic()
                if value <= 0:
                    raise TimeoutError('request deadline exhausted')
                return value
            connection = http.client.HTTPConnection('127.0.0.1', self.config['port'], timeout=remaining())
            connection.connect()
            wire = connection.sock
            def interrupt_io():
                while not settled.wait(min(.01, max(0, deadline-time.monotonic()))):
                    if time.monotonic() >= deadline or (cancel_event is not None and cancel_event.is_set()):
                        break
                if settled.is_set():
                    return
                try:
                    wire.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            watchdog = threading.Thread(target=interrupt_io)
            watchdog.daemon = True
            watchdog.start()
            wire.settimeout(remaining())
            connection.request('POST', '/v1/chat/completions', encoded(payload), {'Content-Type': 'application/json'})
            wire.settimeout(remaining())
            response = connection.getresponse()
            row['http_status'] = response.status
            raw = bytearray()
            # read1 prevents a slow trickle from resetting a whole-body deadline.
            while True:
                remaining()
                if response.isclosed():
                    break
                wire.settimeout(remaining())
                block = response.read1(min(65536, self.config['max_response_bytes']+1-len(raw)))
                if not block:
                    break
                raw.extend(block)
                if len(raw) > self.config['max_response_bytes']:
                    raise ValueError('response byte cap exceeded')
            row['response_sha256'] = hashlib.sha256(raw).hexdigest()
            if not self.config.get('answer_logprobs'):
                row['response_text'] = raw.decode(errors='replace')
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError('invalid endpoint response')
            row['response'] = result
            usage = result.get('usage')
            if isinstance(usage, dict):
                for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    value = usage.get(field)
                    if type(value) is int and value >= 0:
                        row[field] = value
            if self.config.get('answer_logprobs'):
                row['generated_tokens'] = row['completion_tokens']
            if response.status != 200:
                raise ValueError('local endpoint returned non-200 status')
            if context is not None and row['prompt_tokens'] != context['prompt_tokens']:
                raise ValueError('endpoint prompt usage differs from qualified tokenizer')
            choices = result.get('choices')
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError('exactly one completion required')
            content = choices[0]['message']['content']
            if not isinstance(content, str):
                raise ValueError('text completion required')
            if result.get('model') not in (None, self.config['model']):
                raise ValueError('endpoint model does not match requested model')
            if mode := self.config.get('answer_logprobs'):
                from .answer_logprobs import extract
                if role == 'helper' and self.config['answer_labels']:
                    mode = 'label'
                elif role == 'proposal':
                    mode = 'response'
                row['answer_logprobs'] = extract(choices[0], policy=mode, labels=self.config['answer_labels'])
                choices[0].pop('logprobs', None)
            self._check_lock()
            row.update(status='ok', content=content, finish_reason=choices[0].get('finish_reason'))
        except Exception as error:
            # No server/body/error string is copied into an exception message.
            row.update(status='failed', error_type=type(error).__name__)
        except BaseException:
            self.records[call_id] = _load(self._path(call_id))
            raise
        finally:
            settled.set()
            if watchdog is not None:
                watchdog.join()
            if connection is not None:
                connection.close()
            self._busy = False
            # BaseException interruption intentionally leaves the durable pending
            # entry untouched; server execution is uncertain and must be reconciled.
        row['wall_seconds'] = time.monotonic()-start
        row['gpu_seconds'] = (0 if self.config['cpu_mock'] else
                              row['wall_seconds'] if row['status'] == 'ok' and role != 'helper' else None)
        _save(self._path(call_id), row)
        self.records[call_id] = row
        if row['status'] != 'ok':
            raise RecordedFailure(call_id)
        return deepcopy(row)


    def cost(self):
        """Unique logical requests only; recovered completions are not charged twice."""
        rows = list(self.records.values())
        result = {'requests':len(rows), 'cpu_mock':self.config['cpu_mock'],
                  'status_counts':{s:sum(r['status'] == s for r in rows)
                                   for s in ('ok', 'failed', 'pending')},
                  'inference_stack':deepcopy(self.config['inference_stack'])}
        for field in ('wall_seconds', 'gpu_seconds', 'prompt_tokens', 'completion_tokens'):
            known = [r[field] for r in rows if r[field] is not None]
            result['known_'+field] = sum(known)
            result['missing_'+field+'_requests'] = len(rows)-len(known)
            result[field] = sum(known) if len(known) == len(rows) else None
        return result


class BoundCompletion:
    """One logical call for the pinned upstream ``complete`` interface."""
    def __init__(self, session, call_id, role):
        self.session, self.call_id, self.role = session, call_id, role
        self.seed = session.seed(call_id)

    async def complete(self, *, messages, temperature=0, max_tokens=None, seed=None):
        row = self.session.request(self.call_id, role=self.role, messages=messages,
                                   temperature=temperature, max_tokens=max_tokens, seed=seed)
        # Preserve missing usage as unknown; never replace it with fabricated zero.
        return row['content'], row['total_tokens']
