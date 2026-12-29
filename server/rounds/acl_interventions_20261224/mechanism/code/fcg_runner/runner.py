"""CPU-only confined Python candidates with an optional fixed chat pipe broker.

The caller supplies trusted settings, never a model-authored configuration.
Runtime files are system Python/stdlib and ELF dependencies discovered with ldd.
No model call is made unless a broker is explicitly supplied by the GPU driver.
"""
import dataclasses
import hashlib
import http.client
import json
import os
from pathlib import Path
import selectors
import select
import shutil
import subprocess
import tempfile
import time

from .deadline import bounded_seconds
from .server_lifecycle import _TerminationScope
from .local_chat import _save


@dataclasses.dataclass(frozen=True)
class Limits:
    wall_seconds: int = 5
    cpu_seconds: int = 2
    address_bytes: int = 256 * 1024 * 1024
    file_bytes: int = 1024 * 1024
    processes: int = 1
    output_bytes: int = 65536
    request_bytes: int = 16384
    max_calls: int = 4


class ChatBroker:
    """Single endpoint, model and decoding policy fixed by the trusted driver.

    Uses direct HTTP without proxy environment, redirects or candidate URLs.
    Live use belongs inside the GPU lock; CPU tests use a mock HTTP endpoint.
    """
    def __init__(self, port, model, max_tokens=128, timeout=2, *, cpu_mock=False):
        if not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError('invalid loopback port')
        self.port, self.model, self.max_tokens, self.timeout = port, model, max_tokens, timeout
        self.cpu_mock = cpu_mock
        self.records = []

    def __call__(self, request, remaining_seconds):
        start = time.monotonic()
        record = {'attempt':len(self.records), 'model':self.model,
                  'status':'rejected', 'forwarded':False, 'usage':None,
                  'prompt_tokens':None, 'completion_tokens':None,
                  'cpu_mock':self.cpu_mock, 'http_status':None}
        conn = None
        try:
            if not isinstance(request, dict) or set(request) != {'messages'}:
                raise ValueError('messages only')
            messages = request['messages']
            if not isinstance(messages, list) or not 1 <= len(messages) <= 32:
                raise ValueError('message count')
            for message in messages:
                if (not isinstance(message, dict) or set(message) != {'role', 'content'}
                        or message['role'] not in {'system', 'user', 'assistant'}
                        or not isinstance(message['content'], str)):
                    raise ValueError('message schema')
            if remaining_seconds <= 0:
                raise ValueError('deadline exhausted')
            payload = {'model': self.model, 'messages': messages, 'max_tokens': self.max_tokens,
                       'temperature': 0, 'stream': False}
            encoded = json.dumps(payload).encode()
            record['request_sha256'] = hashlib.sha256(encoded).hexdigest()
            conn = http.client.HTTPConnection('127.0.0.1', self.port,
                                              timeout=min(self.timeout, remaining_seconds))
            record.update(status='failed', forwarded=True)
            conn.request('POST', '/v1/chat/completions', encoded, {'Content-Type': 'application/json'})
            response = conn.getresponse()
            record['http_status'] = response.status
            raw = response.read(1024 * 1024 + 1)
            if response.status != 200 or len(raw) > 1024 * 1024:
                raise ValueError('endpoint failure or oversized response')
            result = json.loads(raw)
            usage = result.get('usage')
            if isinstance(usage, dict):
                # Preserve trustworthy usage even if the completion is malformed.
                for key in ['prompt_tokens', 'completion_tokens']:
                    value = usage.get(key)
                    if type(value) is int and value >= 0:
                        record[key] = value
                record['usage'] = {key:record[key] for key in ['prompt_tokens','completion_tokens']}
            content = result['choices'][0]['message']['content']
            if not isinstance(content, str):
                raise ValueError('invalid chat response')
            record['status'] = 'ok'
            return {'content': content}
        except Exception as error:
            record['error_type'] = type(error).__name__
            raise
        finally:
            if conn is not None:
                conn.close()
            record['wall_seconds'] = time.monotonic()-start
            # Live GPU allocation must be measured by the owning job; HTTP
            # elapsed time is not a GPU measurement and failures may outlive it.
            record['gpu_seconds'] = 0 if self.cpu_mock or not record['forwarded'] else None
            self.records.append(record)


def broker_cost(records):
    forwarded = [row for row in records if row['forwarded']]
    result = {'attempts':len(records), 'forwarded':len(forwarded),
              'failed':sum(row['status'] != 'ok' for row in records),
              'wall_seconds':sum(row['wall_seconds'] for row in records)}
    for field in ['prompt_tokens', 'completion_tokens', 'gpu_seconds']:
        known = [row[field] for row in forwarded if row[field] is not None]
        result['known_'+field] = sum(known)
        result[field] = sum(known) if len(known) == len(forwarded) else None
        result['missing_'+field+'_calls'] = len(forwarded)-len(known)
    return result


def system_runtime():
    """Only trusted distribution interpreter and its library dependencies."""
    python = Path(shutil.which('python3', path=os.defpath)).resolve()
    info = json.loads(subprocess.check_output([str(python), '-I', '-S', '-c',
        'import json,sysconfig; print(json.dumps([sysconfig.get_path("stdlib"),sysconfig.get_config_var("DESTSHARED")]))']))
    stdlib, dynload = map(Path, info)
    paths = {stdlib.resolve(), dynload.resolve(), python}
    binaries = [python] + list(dynload.glob('*.so'))
    for binary in binaries:
        text = subprocess.check_output(['ldd', str(binary)], text=True, stderr=subprocess.DEVNULL)
        for line in text.splitlines():
            parts = line.split()
            for token in parts:
                if token.startswith(os.sep) and Path(token).is_file():
                    paths.add(Path(token).resolve())
    # Use the platform's dynamic loader search result, with no installation.
    import ctypes.util
    lib = ctypes.util.find_library('seccomp')
    if not lib:
        raise RuntimeError('libseccomp not installed')
    return str(python), sorted(map(str, paths)), lib


def run_candidate(source, sandbox_root, *, data=None, limits=Limits(), broker=None, runtime=None,
                  writable=True, uid=None):
    """Run one source string; retain its fresh directory and bounded audit output.

    Caller data mapping contains relative regular file paths and bytes/text only.
    The UID is a trusted caller setting for separating sandbox workloads.
    No source directory, inherited file descriptor or environment is accepted.
    """
    # Scoped handlers are installed before any child or pipe is created. The
    # same BaseException type is used by the owning server, so uncertain stages
    # remain pending through both cleanup layers.
    with _TerminationScope() as termination:
        result = _run_candidate(source, sandbox_root, data=data, limits=limits,
            broker=broker, runtime=runtime, writable=writable, uid=uid, termination=termination)
        termination.check()
        return result


def _run_candidate(source, sandbox_root, *, data, limits, broker, runtime, writable, uid,
                   termination):
    if os.geteuid() != 0:
        raise RuntimeError('trusted launcher requires root to use setpriv')
    if min(dataclasses.asdict(limits).values()) <= 0 or limits.wall_seconds > 300:
        raise ValueError('positive limits with a wall ceiling of 300 seconds required')
    import pwd, grp
    uid = pwd.getpwnam('nobody').pw_uid if uid is None else uid
    if type(uid) is not int or not 0 < uid < 2**32 - 1:
        raise ValueError('a non-root numeric sandbox UID is required')
    gid = grp.getgrnam('nogroup').gr_gid
    limits = dataclasses.replace(limits, wall_seconds=bounded_seconds(limits.wall_seconds))
    root = Path(sandbox_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='candidate_', dir=root))
    os.chmod(work, 0o777)  # nobody owns only this newly created directory
    os.chown(work, uid, gid)
    os.chmod(work, 0o700)
    (work / 'candidate.py').write_text(source)
    for name, content in (data or {}).items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or name == 'candidate.py':
            raise ValueError('invalid task data path')
        destination = work / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content.encode() if isinstance(content, str) else content)
    for path in work.rglob('*'):
        os.chmod(path, 0o755 if path.is_dir() else 0o644)
    python, read_paths, seccomp = runtime or system_runtime()
    if type(writable) is not bool:
        raise ValueError('writable must be a trusted Boolean')
    config = {'workdir': str(work), 'runtime_read_paths': read_paths,
              'seccomp_library': seccomp, 'writable': writable, 'process_limit': limits.processes}
    command = ['timeout', '--foreground', '--signal=KILL', str(limits.wall_seconds),
        'prlimit', f'--cpu={limits.cpu_seconds}:{limits.cpu_seconds}',
        f'--as={limits.address_bytes}:{limits.address_bytes}',
        f'--fsize={limits.file_bytes}:{limits.file_bytes}',
        '--core=0:0', '--nofile=64:64',
        'setpriv', '--reuid', str(uid), '--regid', str(gid), '--clear-groups', '--no-new-privs',
        python, '-I', '-S', '-B', str(Path(__file__).with_name('runner_child.py').resolve()),
        json.dumps(config)]
    broker_start = len(broker.records) if isinstance(broker, ChatBroker) else None
    start = time.monotonic()
    proc = selector = None
    descriptors = set()
    output = {'stdout': bytearray(), 'stderr': bytearray()}
    pending = bytearray()
    calls, failure = 0, None
    interrupted = True
    try:
        # No asynchronous exception may land between resource creation and
        # recording ownership. Deferral changes handlers, not the signal mask.
        with termination.defer():
            request_read, request_write = os.pipe()
            descriptors.update((request_read, request_write))
            response_read, response_write = os.pipe()
            descriptors.update((response_read, response_write))
            env = {'LANG': 'C.UTF-8', 'FCG_REQUEST_FD': str(request_write),
                   'FCG_RESPONSE_FD': str(response_read)}
            proc = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, close_fds=True,
                pass_fds=(request_write, response_read), start_new_session=True)
            for fd in (request_write, response_read):
                os.close(fd)
                descriptors.remove(fd)
        termination.check()
        selector = selectors.DefaultSelector()
        streams = {proc.stdout.fileno(): 'stdout', proc.stderr.fileno(): 'stderr', request_read: 'request'}
        for fd, name in streams.items():
            os.set_blocking(fd, False)
            selector.register(fd, selectors.EVENT_READ, name)
        os.set_blocking(response_write, False)
        while selector.get_map():
            remaining = limits.wall_seconds + .5 - (time.monotonic()-start)
            if remaining <= 0:
                failure = 'wall_limit'
                break
            for key, _ in selector.select(min(.1, remaining)):
                chunk = os.read(key.fd, 4096)
                if not chunk:
                    selector.unregister(key.fd)
                    if key.data == 'request' and pending:
                        failure = 'incomplete_request'
                        break
                    continue
                if key.data != 'request':
                    output[key.data].extend(chunk)
                    if sum(map(len, output.values())) > limits.output_bytes:
                        failure = 'output_limit'
                        break
                    continue
                pending.extend(chunk)
                if len(pending) > limits.request_bytes:
                    failure = 'request_limit'
                    break
                while b'\n' in pending:
                    raw, _, rest = pending.partition(b'\n')
                    pending = bytearray(rest)
                    calls += 1
                    if calls > limits.max_calls:
                        failure = 'call_limit'
                        break
                    try:
                        if broker is None:
                            raise ValueError('no broker configured')
                        call_remaining = limits.wall_seconds - (time.monotonic()-start)
                        reply = broker(json.loads(raw), call_remaining)
                        encoded = json.dumps(reply).encode()+b'\n'
                        if len(encoded) > min(limits.output_bytes, 1048576):
                            raise ValueError('broker response too large')
                        # Batched completions can exceed PIPE_BUF. Bound and
                        # finish partial writes against the same execution
                        # deadline; the confined child reads one newline frame.
                        view = memoryview(encoded)
                        while view:
                            left = limits.wall_seconds-(time.monotonic()-start)
                            if left <= 0:
                                raise TimeoutError('broker reply deadline exhausted')
                            if not select.select([], [response_write], [], left)[1]:
                                raise TimeoutError('broker reply deadline exhausted')
                            try:
                                written = os.write(response_write, view)
                            except BlockingIOError:
                                continue
                            view = view[written:]
                    except Exception:
                        failure = 'broker_rejected'
                        break
                if failure:
                    break
            if failure:
                break
        interrupted = False
    finally:
        # Let the existing timeout monitor reap its one non-forking child. Killing
        # the monitor itself would orphan that child. Repeated signals cannot
        # interrupt this wait, and no new evaluation deadline is created.
        with termination.defer():
            try:
                if selector is not None:
                    selector.close()
            finally:
                try:
                    for fd in descriptors:
                        os.close(fd)
                    if proc is not None:
                        proc.stdout.close()
                        proc.stderr.close()
                finally:
                    if proc is not None:
                        proc.wait(timeout=max(.01, limits.wall_seconds + 2 - (time.monotonic()-start)))
                        cleanup = dict(pid=proc.pid, returncode=proc.returncode,
                            reaped=True, interrupted=interrupted or bool(termination.signals),
                            signals=termination.signals, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                            wall_seconds=time.monotonic()-start)
                        # Outside the child-writable directory; persistence cannot
                        # prevent reaping. An interrupted stage has no result.
                        try:
                            _save(work.with_suffix('.cleanup.json'), cleanup)
                        except Exception:
                            if not interrupted:
                                termination.check()
                                raise
    termination.check()
    returncode = proc.returncode
    result = {'returncode': returncode, 'failure': failure,
        'status': 'ok' if returncode == 0 and failure is None else 'failed',
        'wall_seconds': time.monotonic()-start, 'gpu_seconds': 0,
        'prompt_tokens': None, 'completion_tokens': None, 'broker_calls': calls,
        'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'limits': dataclasses.asdict(limits), 'workdir': str(work), 'writable': writable,
        **{key: bytes(value[:limits.output_bytes]).decode(errors='replace') for key, value in output.items()}}
    if broker_start is not None:
        records = broker.records[broker_start:]
        from .helper_broker import HelperBroker
        cost = broker.cost() if isinstance(broker, HelperBroker) else broker_cost(records)
        result.update(broker_records=records, broker_cost=cost,
                      gpu_seconds=cost['gpu_seconds'])
        # Mock usage is synthetic and is never experimental token consumption.
        if not broker.cpu_mock:
            result.update(prompt_tokens=cost['prompt_tokens'], completion_tokens=cost['completion_tokens'])
    return result
