"""Owned CPU server qualification; live serving remains deliberately gated.

Only trusted fixture commands belong here. A frozen vLLM command, tokenization
probe and controller integration must be qualified before live use.
No process from another session is signalled and no occupied port is queried.
"""
from contextlib import contextmanager, nullcontext
import ctypes
from datetime import datetime, timezone
import http.client
import json
import math
import os
import platform
import re
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

from .local_chat import _save, digest


class StartupExit(RuntimeError):
    """A known server exit before readiness; no model request was dispatched."""


def memory_profile_failure(path):
    """Classify only the inspected vLLM assertion in a bounded owned log tail."""
    with Path(path).open('rb') as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell()-65536))
        tail = handle.read(65536)
    match = re.search(rb'AssertionError: Error in memory profiling\. '
        rb'Initial free memory [0-9]+(?:\.[0-9]+)? GiB, '
        rb'current free memory [0-9]+(?:\.[0-9]+)? GiB\.', tail)
    return dict(retryable=bool(match), log_tail_sha256=__import__('hashlib').sha256(tail).hexdigest(),
                log_tail_bytes=len(tail), reason='memory_profiling_assertion' if match else 'unclassified_exit')


class ServerTermination(BaseException):
    """Outer termination is not a failed candidate or a settled model request."""
    def __init__(self, signum):
        self.signum = int(signum)
        super().__init__('server owner received '+signal.Signals(signum).name)


class _TerminationScope:
    def __init__(self):
        self.signals = []
        self.deferred = 0
        self.raised = False
        self.previous = {}

    def _handle(self, signum, frame):
        # No I/O in a handler. Retain a bounded record; the first signal wins.
        if len(self.signals) < 64:
            self.signals.append(int(signum))
        if not self.deferred and not self.raised:
            self.check()

    def check(self):
        if self.signals:
            self.raised = True
            raise ServerTermination(self.signals[0])

    @contextmanager
    def defer(self):
        self.deferred += 1
        try:
            yield
        finally:
            self.deferred -= 1

    def __enter__(self):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError('termination handling requires the main thread')
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                self.previous[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)


def _pidfd_open(pid):
    # The shared Python build omits these wrappers; use the Linux ABI directly.
    if platform.machine() not in ('x86_64', 'aarch64'):
        raise RuntimeError('pidfd syscall numbers unqualified on this architecture')
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def _pidfd_signal(fd, sig):
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(424, ctypes.c_int(fd), ctypes.c_int(sig),
                          ctypes.c_void_p(0), ctypes.c_uint(0))
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def identity(pid):
    """Linux start ticks distinguish a reused numeric PID; no command/env reads."""
    try:
        fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, state=fields[0], parent=int(fields[1]), group=int(fields[2]),
                    session=int(fields[3]), start=int(fields[19]))
    except (FileNotFoundError, ProcessLookupError):
        return None


class OwnedServer:
    def __init__(self, directory, *, job, command, model, port,
                 startup_seconds=5, cleanup_seconds=2, max_startup_attempts=1,
                 serving_environment=None):
        # This gate is independent of every existing controller/evaluator gate.
        if not job.config['cpu_mock'] and serving_environment is None:
            raise RuntimeError('live server command and controller lifecycle unqualified')
        job._check_lock()
        self.serving_environment = None if serving_environment is None else dict(serving_environment)
        self.environment_digest = digest(self.serving_environment)
        if model != job.config['model'] or not isinstance(command, (list, tuple)) or not command:
            raise ValueError('fixed command and owning model required')
        if any(not isinstance(v, str) or not v or '\0' in v for v in command):
            raise ValueError('invalid command argument')
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError('unprivileged loopback port required')
        for value in (startup_seconds, cleanup_seconds):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= (60 if job.config['cpu_mock'] else 600):
                raise ValueError('bounded positive lifecycle deadline required')
        if type(max_startup_attempts) is not int or not 1 <= max_startup_attempts <= 3:
            raise ValueError('one to three total startup attempts required')
        self.max_startup_attempts = max_startup_attempts
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory/'lifecycle.json'
        # Exclusive creation prevents accidental adoption/restart of old evidence.
        with (self.directory/'owner').open('x') as handle:
            handle.write(str(os.getpid()))
        self.job, self.command, self.model, self.port = job, tuple(command), model, port
        self.startup_seconds, self.cleanup_seconds = startup_seconds, cleanup_seconds
        self.owner = (os.getpid(), threading.get_ident())
        self.group_managed = os.environ.get('FCG_GPU_GROUP_MANAGED') == '1'
        self.process = None
        self.root = None
        self.owned = {}
        self.log = None
        self.used = False
        self._termination = None
        self.row = dict(cpu_mock=job.config['cpu_mock'], gpu_seconds=0 if job.config['cpu_mock'] else None, model=model, revision=job.config['revision'],
            command=list(command), job_id=job.config['job_id'], port=port, events=[],
            max_startup_attempts=max_startup_attempts,
            status='created', source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
        self.frozen = digest([list(command), model, port, max_startup_attempts])
        self._event('created')

    def _check_owner(self):
        if self.owner != (os.getpid(), threading.get_ident()):
            raise RuntimeError('server must be managed by its owning process and thread')

    def _event(self, name, **fields):
        self.row['events'].append(dict(event=name, monotonic=time.monotonic(),
            utc=datetime.now(timezone.utc).isoformat(), **fields))
        _save(self.path, self.row)

    def _discover(self):
        if self.root is None:
            return {}
        candidates = {}
        for path in Path('/proc').iterdir():
            if not path.name.isdecimal():
                continue
            item = identity(int(path.name))
            if item and item['start'] >= self.root['start']:
                if self.group_managed and item['group'] == self.root['group']:
                    candidates[item['pid']] = item
                elif not self.group_managed and item['session'] == self.root['pid']:
                    self.owned[item['pid']] = item
        if self.group_managed:
            # In a shared workload group only this server's subtree belongs
            # here. The outer subreaper also handles unobserved orphans.
            roots = {pid for pid, item in self.owned.items() if
                     candidates.get(pid, {}).get('start') == item['start']}
            while True:
                additions = {pid: item for pid, item in candidates.items()
                             if pid not in roots and item['parent'] in roots}
                if not additions:
                    break
                self.owned.update(additions)
                roots.update(additions)
        alive = {}
        for pid, known in self.owned.items():
            item = identity(pid)
            if item and item['start'] == known['start'] and item['state'] != 'Z':
                alive[pid] = item
        return alive

    def _owns_listener(self):
        alive = self._discover()
        wanted = '0100007F:%04X' % self.port
        inodes = set()
        for line in Path('/proc/net/tcp').read_text().splitlines()[1:]:
            fields = line.split()
            if fields[1] == wanted and fields[3] == '0A':
                inodes.add('socket:['+fields[9]+']')
        owners = set()
        for pid in alive:
            try:
                for fd in (Path('/proc')/str(pid)/'fd').iterdir():
                    try:
                        if os.readlink(fd) in inodes:
                            owners.add(pid)
                    except FileNotFoundError:
                        pass
            except FileNotFoundError:
                pass
        return bool(owners)

    def _probe(self, deadline):
        # No urllib/proxy/redirect machinery, arbitrary paths or chat requests.
        connection = http.client.HTTPConnection('127.0.0.1', self.port,
            timeout=max(0.001, min(0.2, deadline-time.monotonic())))
        settled, watchdog = threading.Event(), None
        try:
            connection.connect()
            wire = connection.sock
            def interrupt_io():
                if not settled.wait(max(0, deadline-time.monotonic())):
                    try:
                        wire.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            watchdog = threading.Thread(target=interrupt_io, daemon=True)
            watchdog.start()
            connection.request('GET', '/v1/models')
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError('readiness status must be 200; redirects forbidden')
            chunks, size = [], 0
            while size <= 16384:
                if time.monotonic() >= deadline:
                    raise TimeoutError('readiness body deadline exhausted')
                block = response.read1(min(4096, 16385-size))
                if not block:
                    break
                chunks.append(block)
                size += len(block)
            body = b''.join(chunks)
            if len(body) > 16384:
                raise ValueError('readiness response exceeds limit')
            value = json.loads(body)
            if value.get('object') != 'list' or [r.get('id') for r in value.get('data', [])] != [self.model]:
                raise ValueError('served model identity mismatch')
        finally:
            settled.set()
            connection.close()
            if watchdog is not None:
                watchdog.join()

    def start(self):
        self._check_owner()
        if self.used or digest([list(self.command), self.model, self.port, self.max_startup_attempts]) != self.frozen:
            raise RuntimeError('server identity already used or changed')
        self.used = True
        try:
            with self.job.operation('startup', 'server/startup'):
                deadline = min(time.monotonic()+self.startup_seconds, self.job.row['expires_at'])
                for attempt in range(1, self.max_startup_attempts+1):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('server readiness deadline exhausted')
                    if self._termination:
                        self._termination.check()
                    self.row['status'] = 'starting'
                    self._event('startup_attempt', attempt=attempt, deadline=deadline)
                    try:
                        return self._start_attempt(attempt, deadline)
                    except StartupExit:
                        # Cleanup and its durable event must succeed before retry.
                        self.cleanup()
                        decision = memory_profile_failure(self.log_path)
                        self._event('startup_exit', attempt=attempt,
                            returncode=self.process.returncode, **decision)
                        if (self.process.returncode == 0 or not decision['retryable'] or
                                attempt == self.max_startup_attempts):
                            raise
                        if self._discover():
                            raise RuntimeError('cannot retry with owned processes alive')
                        # Keep previous identities/events. The next attempt uses
                        # the same absolute deadline and accounting operation.
        except BaseException:
            self.cleanup()
            raise

    def _start_attempt(self, attempt, deadline):
        # Prove cleanup primitives exist before creating any child.
        fd = _pidfd_open(os.getpid())
        try:
            _pidfd_signal(fd, 0)
        finally:
            os.close(fd)
        # Binding proves vacancy without ever contacting an existing port.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as check:
            check.bind(('127.0.0.1', self.port))
        self._event('spawn_pending')
        self.log_path = self.directory/('server.log' if attempt == 1 else 'server_attempt_'+str(attempt)+'.log')
        self.log = self.log_path.open('xb')
        env = {'PATH': os.defpath, 'LANG': 'C.UTF-8', 'PYTHONDONTWRITEBYTECODE':'1',
               'CUDA_VISIBLE_DEVICES':'', 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1'}
        if digest(self.serving_environment) != self.environment_digest:
            raise ValueError('serving environment changed')
        if self.serving_environment is not None:
            env = dict(self.serving_environment)
        # A signal between Popen and identity registration must not orphan
        # a child. Only running() installs the scoped termination handler.
        with self._termination.defer() if self._termination else nullcontext():
            self.process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL,
                stdout=self.log, stderr=subprocess.STDOUT, env=env,
                close_fds=True, start_new_session=not self.group_managed)
            self.root = identity(self.process.pid)
            expected_group = os.getpgrp() if self.group_managed else self.process.pid
            if self.root is None or self.root['group'] != expected_group:
                raise RuntimeError('child session identity unavailable')
            self.owned[self.process.pid] = self.root
        if self._termination:
            self._termination.check()
        self._event('spawned', child=self.root, attempt=attempt, log=str(self.log_path))
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise StartupExit('server exited before readiness')
            if self._owns_listener():
                try:
                    self._probe(deadline)
                except (ConnectionError, TimeoutError, OSError):
                    pass
                else:
                    if self.process.poll() is not None or not self._owns_listener():
                        raise RuntimeError('server lost ownership during readiness')
                    self.row['status'] = 'ready'
                    self._event('ready')
                    return self
            time.sleep(min(0.02, max(0, deadline-time.monotonic())))
        raise TimeoutError('server readiness deadline exhausted')

    def cleanup(self):
        """Never depend on accounting or journal writes before releasing children."""
        with self._termination.defer() if self._termination else nullcontext():
            self._cleanup()

    def _cleanup(self):
        self._check_owner()
        if self.row['status'] == 'stopped':
            return
        began = time.monotonic()
        signals = []
        # Freeze children before TERM to prevent a trusted engine from starting
        # more workers during teardown. Numeric PIDs with verified start times only.
        for sig in (signal.SIGSTOP, signal.SIGTERM, signal.SIGCONT, signal.SIGKILL):
            alive = self._discover()
            for pid in sorted(alive, reverse=True):
                known = alive[pid]
                try:
                    fd = _pidfd_open(pid)
                    try:
                        current = identity(pid)
                        if current and current['start'] == known['start']:
                            _pidfd_signal(fd, sig)
                            signals.append(dict(pid=pid, start=known['start'], signal=int(sig)))
                    finally:
                        os.close(fd)
                except ProcessLookupError:
                    pass
            if sig in (signal.SIGCONT, signal.SIGKILL):
                deadline = time.monotonic()+self.cleanup_seconds
                while self._discover() and time.monotonic() < deadline:
                    time.sleep(0.01)
        if self.process is not None:
            self.process.wait(timeout=self.cleanup_seconds)
        remaining = self._discover()
        if self.log is not None:
            self.log.close()
        self.row['status'] = 'cleanup_failed' if remaining else 'stopped'
        self._event('cleanup', started_at=began, finished_at=time.monotonic(),
            signals=signals, remaining=list(remaining), owned=list(self.owned.values()))
        if remaining:
            raise RuntimeError('owned server processes remain after cleanup')

    @contextmanager
    def running(self):
        self._check_owner()
        if self._termination is not None:
            raise RuntimeError('server lifecycle already active')
        with _TerminationScope() as termination:
            self._termination = termination
            try:
                self.start()
                try:
                    yield self
                except BaseException:
                    # Preserve the original request/stage interruption. Attempting
                    # teardown admission here would replace it with PendingOperation.
                    self.cleanup()
                    raise
                else:
                    # Pending/expired/poisoned accounting cannot prevent cleanup.
                    with termination.defer():
                        try:
                            with self.job.operation('teardown', 'server/teardown'):
                                self.cleanup()
                                termination.check()
                        finally:
                            self.cleanup()
            finally:
                try:
                    with termination.defer():
                        try:
                            self.cleanup()
                        finally:
                            if termination.signals:
                                self._event('termination', signals=list(termination.signals),
                                    cleanup_status=self.row['status'])
                finally:
                    self._termination = None
                    # Preserve termination even if admission or evidence writes
                    # failed. No pending request/operation is settled here.
                    termination.check()
