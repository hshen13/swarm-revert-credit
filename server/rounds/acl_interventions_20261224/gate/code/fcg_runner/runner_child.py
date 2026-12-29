"""Trusted bootstrap. Executed by system Python -I -S after privilege dropping.

No third-party imports. This module must never import or evaluate a candidate
before all restrictions are installed. Linux x86_64 is deliberately required.
"""
import ctypes
import errno
import json
import os
import platform
import resource
import sys


class Ruleset(ctypes.Structure):
    _fields_ = [('handled_access_fs', ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int)]


class ArgCompare(ctypes.Structure):
    _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int),
                ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]


def restrict(config):
    if platform.machine() != 'x86_64' or os.geteuid() == 0 or os.getgroups():
        raise RuntimeError('unsupported architecture or privilege drop failed')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(39, 0, 0, 0, 0) != 1:  # PR_GET_NO_NEW_PRIVS
        raise RuntimeError('no_new_privs missing')
    # Load seccomp before file confinement; retain only the library handle.
    sec = ctypes.CDLL(config['seccomp_library'], use_errno=True)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_syscall_resolve_name.restype = ctypes.c_int
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    sec.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_uint, ctypes.POINTER(ArgCompare)]
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 1:
        raise RuntimeError('Landlock unavailable')
    # Handle all ABI-1 filesystem rights; extra ABI rights are not assumed.
    handled = (1 << 13) - 1
    rule = Ruleset(handled)
    ruleset_fd = libc.syscall(444, ctypes.byref(rule), ctypes.sizeof(rule), 0)
    if ruleset_fd < 0:
        raise OSError(ctypes.get_errno(), 'Landlock create')
    try:
        entries = [(config['workdir'], handled if config['writable'] else (1 << 2) | (1 << 3))]
        entries += [(p, (1 << 2) | ((1 << 3) if os.path.isdir(p) else 0))
                    for p in config['runtime_read_paths']]
        for path, access in entries:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                attr = PathRule(access, fd)
                if libc.syscall(445, ruleset_fd, 1, ctypes.byref(attr), 0) != 0:
                    raise OSError(ctypes.get_errno(), 'Landlock add')
            finally:
                os.close(fd)
        if libc.syscall(446, ruleset_fd, 0) != 0:
            raise OSError(ctypes.get_errno(), 'Landlock restrict')
    finally:
        os.close(ruleset_fd)
    # Fail closed: sockets/socketpair, clone/fork/exec, kill, ptrace, process_vm,
    # io_uring, mount, BPF, namespace and truncate/chmod syscalls are absent.
    # ABI 1 does not mediate truncate, so neither truncate syscall is allowed.
    allowed = '''read write readv writev close fstat newfstatat stat lstat
        lseek pread64 pwrite64 openat open access faccessat getdents64 readlink
        readlinkat mmap mprotect munmap mremap brk madvise futex
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack
        clock_gettime clock_nanosleep nanosleep gettimeofday time
        getpid getppid gettid getuid geteuid getgid getegid getgroups uname
        getrandom getcwd chdir fchdir mkdir mkdirat rmdir unlink unlinkat
        rename renameat renameat2 symlink symlinkat dup dup2 dup3 fcntl
        poll ppoll select pselect6 sched_yield sched_getaffinity getrusage
        getrlimit restart_syscall exit exit_group'''.split()
    if not config['writable']:
        allowed.remove('open')
        allowed.remove('openat')
    ctx = sec.seccomp_init(0x00050000 | errno.EPERM)
    if not ctx:
        raise RuntimeError('seccomp init')
    try:
        for name in allowed:
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or sec.seccomp_rule_add(ctx, 0x7fff0000, number, 0) != 0:
                raise RuntimeError('seccomp rule ' + name)
        if not config['writable']:
            # ABI 1 does not mediate O_RDONLY|O_TRUNC: deny every mutating
            # open flag even when the requested access mode is read-only.
            mask = (os.O_ACCMODE | os.O_CREAT | os.O_TRUNC | os.O_APPEND
                    | (os.O_TMPFILE & ~os.O_DIRECTORY))
            for name, index in [('open', 1), ('openat', 2)]:
                args = (ArgCompare * 1)(ArgCompare(index, 7, mask, 0))  # MASKED_EQ
                number = sec.seccomp_syscall_resolve_name(name.encode())
                if sec.seccomp_rule_add_array(ctx, 0x7fff0000, number, 1, args) != 0:
                    raise RuntimeError('seccomp readonly open ' + name)
        # libc getrlimit uses prlimit64. Permit reads of this process only;
        # forbid changing limits or inspecting another process. prctl only
        # exposes the already-set no_new_privs flag, never changes it.
        for name, comparisons in [('prlimit64', [(0, 0), (2, 0)]),
                                   ('prctl', [(0, 39)])]:
            args = (ArgCompare * len(comparisons))(
                *(ArgCompare(index, 4, value, 0) for index, value in comparisons))
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if sec.seccomp_rule_add_array(ctx, 0x7fff0000, number, len(args), args) != 0:
                raise RuntimeError('seccomp argument rule ' + name)
        if sec.seccomp_load(ctx) != 0:
            raise RuntimeError('seccomp load')
    finally:
        sec.seccomp_release(ctx)
    return abi


def main():
    try:
        config = json.loads(sys.argv[1])
        os.chdir(config['workdir'])
        # RLIMIT_NPROC is per UID. Applying it before setpriv execs Python
        # makes unrelated sandboxes owned by nobody prevent interpreter startup.
        if 'process_limit' in config:
            count = config['process_limit']
            resource.setrlimit(resource.RLIMIT_NPROC, (count, count))
        restrict(config)
    except Exception as exc:
        print('confinement_setup_failed:' + type(exc).__name__, file=sys.stderr)
        return 125
    # All data are already in the fresh directory. Isolated interpreter prevents
    # startup imports from the working directory or inherited Python paths.
    sys.path.insert(0, config['workdir'])
    with open('candidate.py', encoding='utf-8') as stream:
        source = stream.read()
    namespace = {'__name__': '__main__', '__file__': 'candidate.py'}
    exec(compile(source, 'candidate.py', 'exec'), namespace)
    return 0


if __name__ == '__main__':
    sys.exit(main())
