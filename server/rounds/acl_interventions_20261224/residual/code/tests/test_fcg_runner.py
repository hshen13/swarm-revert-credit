"""Adversarial CPU probes for the candidate runner; never contacts real models."""
import dataclasses
import json
import os
from pathlib import Path
import tempfile
import unittest
from fcg_runner.runner import Limits, run_candidate, system_runtime
from swarm.runtime import ROOT

PROBES = ROOT / "results/runner/sandbox_probe"



class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = system_runtime()
        cls.root = PROBES / 'sandbox'
        (PROBES / 'data').mkdir(parents=True, exist_ok=True)
        cls.results = []

    def run_code(self, source, **kwargs):
        result = run_candidate(source, self.root, runtime=self.runtime, **kwargs)
        self.results.append({'test': self.id(), **result})
        return result

    def ok(self, result):
        self.assertEqual(result['status'], 'ok', result)
        self.assertEqual(result['stderr'], '', result)
        return json.loads(result['stdout'])

    def test_identity_environment_and_limits(self):
        result = self.run_code('''import os, json, resource, ctypes
print(json.dumps({'nnp':ctypes.CDLL(None).prctl(39,0,0,0,0),'uid':os.getuid(),'euid':os.geteuid(),'groups':os.getgroups(),
'env':dict(os.environ), 'cpu':resource.getrlimit(resource.RLIMIT_CPU),
'as':resource.getrlimit(resource.RLIMIT_AS),'file':resource.getrlimit(resource.RLIMIT_FSIZE),
'nproc':resource.getrlimit(resource.RLIMIT_NPROC)}))''')
        info = self.ok(result)
        self.assertEqual(info['nnp'], 1)
        self.assertNotEqual(info['uid'], 0)
        self.assertEqual(info['uid'], info['euid'])
        self.assertEqual(info['groups'], [])
        self.assertEqual(set(info['env']), {'LANG', 'FCG_REQUEST_FD', 'FCG_RESPONSE_FD'})
        self.assertEqual(info['cpu'], [2, 2])
        self.assertEqual(info['nproc'], [1, 1])
        self.assertEqual(info['as'], [268435456]*2)
        self.assertEqual(info['file'], [1048576]*2)

    def test_file_reads_writes_and_escape(self):
        outside = PROBES / 'data/runner_probe_sentinel.txt'
        outside.write_text('public test sentinel')
        # Make DAC permissive: success must depend on Landlock, not root ownership.
        outside.chmod(0o666)
        root_path = str(Path.home())
        probes = [str(outside), str(ROOT / 'STATE.md'), root_path,
                  str(ROOT.parent / 'arr_sd_shared' / 'MODEL_POOL.json'),
                  str(ROOT.parent / '.hf_home'),
                  os.sep+'proc/self/environ', os.sep+'dev/nvidia0']
        source = '''import os,json
paths = %r
out={}
for path in paths:
    try:
        fd=os.open(path,os.O_RDONLY);os.close(fd);out[path]=False
    except OSError: out[path]=True
for mode in ['w','a']:
    try:
        open(%r,mode).close();out[mode]=False
    except OSError: out[mode]=True
os.symlink(%r,'escape')
try:
    open('escape').close();out['symlink']=False
except OSError: out['symlink']=True
try:
    os.truncate(%r,0);out['truncate']=False
except OSError: out['truncate']=True
open('own.txt','w').write('allowed')
out['task_read']=open('task.txt').read()=='task input'
out['own_write']=open('own.txt').read()=='allowed'
print(json.dumps(out))''' % (probes, str(outside), str(outside), str(outside))
        self.assertTrue(all(self.ok(self.run_code(source, data={'task.txt':'task input'})).values()))
        self.assertEqual(outside.read_text(), 'public test sentinel')

    def test_inherited_descriptor_not_available(self):
        path = PROBES / 'data/runner_fd_sentinel.txt'
        path.write_text('descriptor must not leak')
        with path.open('rb') as stream:
            fd = stream.fileno()
            os.set_inheritable(fd, True)
            source = '''import os,json
try: value=os.pread(%d,64,0); denied=False
except OSError: denied=True
print(json.dumps(denied))''' % fd
            self.assertTrue(self.ok(self.run_code(source)))

    def test_network_families_and_socketpair_blocked(self):
        source = '''import socket,json
out={}
for name in ['AF_INET','AF_INET6','AF_NETLINK','AF_PACKET','AF_UNIX']:
    try:
        s=socket.socket(getattr(socket,name),socket.SOCK_DGRAM);s.close();out[name]=False
    except OSError: out[name]=True
try:
    a,b=socket.socketpair();a.close();b.close();out['pair']=False
except OSError: out['pair']=True
print(json.dumps(out))'''
        self.assertTrue(all(self.ok(self.run_code(source)).values()))

    def test_process_privilege_and_kernel_interfaces_blocked(self):
        # Test signal 0 only (no real signal sent), and invalid ptrace target.
        source = '''import os,ctypes,json
lib=ctypes.CDLL(None,use_errno=True)
out={}
for name,fn in [('uid',lambda:os.setuid(0)),('fork',os.fork),
                ('signal',lambda:os.kill(os.getppid(),0))]:
    try: fn();out[name]=False
    except OSError: out[name]=True
for name,number,args in [('ptrace',101,(16,0,0,0)),('io_uring',425,(1,0)),
                        ('unshare',272,(0,)),('execve',59,(0,0,0)),
                        ('prlimit_write',302,(0,0,1,0)),('clear_nnp',157,(38,0,0,0,0))]:
    ctypes.set_errno(0)
    out[name]=lib.syscall(number,*args)==-1 and ctypes.get_errno()==1
print(json.dumps(out))'''
        self.assertTrue(all(self.ok(self.run_code(source)).values()))

    def test_memory_and_file_limits(self):
        source = '''import json
out={}
try: x=bytearray(512*1024*1024);out['memory']=False
except MemoryError: out['memory']=True
try:
    with open('large','wb') as f: f.write(b'x'*(2*1024*1024))
    out['file']=False
except OSError: out['file']=True
print(json.dumps(out))'''
        self.assertTrue(all(self.ok(self.run_code(source)).values()))

    def test_cpu_limit_and_next_candidate_continues(self):
        result = self.run_code('while True: pass', limits=dataclasses.replace(Limits(), cpu_seconds=1, wall_seconds=3))
        self.assertEqual(result['status'], 'failed')
        self.assertLess(result['wall_seconds'], 3)
        self.assertEqual(self.ok(self.run_code('print("true")')), True)

    def test_wall_limit(self):
        result = self.run_code('import time; time.sleep(10)', limits=dataclasses.replace(Limits(), wall_seconds=1))
        self.assertEqual(result['status'], 'failed')
        self.assertLess(result['wall_seconds'], 2)

    def test_output_and_request_limits(self):
        result = self.run_code('print("x"*100000)', limits=dataclasses.replace(Limits(), wall_seconds=1))
        self.assertEqual(result['failure'], 'output_limit')
        result = self.run_code('import os; os.write(int(os.environ["FCG_REQUEST_FD"]),b"x"*20000)',
                               limits=dataclasses.replace(Limits(), wall_seconds=1))
        self.assertEqual(result['failure'], 'request_limit')

    def test_sibling_directory_read_denied(self):
        previous = self.run_code('open("private","w").write("test")')
        path = str(Path(previous['workdir'])/'private')
        source = '''import json
try: open(%r).close(); denied=False
except OSError: denied=True
print(json.dumps(denied))''' % path
        self.assertTrue(self.ok(self.run_code(source)))

    def test_setup_fails_closed(self):
        python, paths, lib = self.runtime
        result = run_candidate('print("must not execute")', self.root,
                               runtime=(python, paths+['missing-runtime-file'], lib))
        self.results.append({'test':self.id(), **result})
        self.assertEqual(result['returncode'], 125)
        self.assertEqual(result['stdout'], '')

    def test_readonly_disk_policy_blocks_mutations(self):
        source = '''import os,json,ctypes
out={}
for name,flags in [('write',os.O_WRONLY),('create',os.O_RDONLY|os.O_CREAT),
                   ('truncate',os.O_RDONLY|os.O_TRUNC),('append',os.O_RDONLY|os.O_APPEND),
                   ('temporary',os.O_TMPFILE|os.O_RDWR)]:
    try:
        fd=os.open('.' if name=='temporary' else 'task.txt',flags,0o600)
        os.close(fd);out[name]=False
    except OSError:out[name]=True
for name,fn in [('mkdir',lambda:os.mkdir('many')),('unlink',lambda:os.unlink('task.txt')),
                ('rename',lambda:os.rename('task.txt','moved')),
                ('symlink',lambda:os.symlink('task.txt','alias')),
                ('truncate_syscall',lambda:os.truncate('task.txt',0))]:
    try:fn();out[name]=False
    except OSError:out[name]=True
lib=ctypes.CDLL(None,use_errno=True)
for name,number,args in [('raw_open',2,(b'task.txt',os.O_RDONLY|os.O_TRUNC,0)),
                         ('raw_openat',257,(-100,b'task.txt',os.O_RDONLY|os.O_TRUNC,0)),
                         ('openat2',437,(-100,b'task.txt',0,0))]:
    out[name]=lib.syscall(number,*args)==-1
out['read']=open('task.txt').read()=='keep'
out['list']='task.txt' in os.listdir('.')
print(json.dumps(out))'''
        result = self.run_code(source, data={'task.txt':'keep'}, writable=False)
        self.assertTrue(all(self.ok(result).values()))
        self.assertEqual((Path(result['workdir'])/'task.txt').read_text(), 'keep')
        self.assertEqual(set(p.name for p in Path(result['workdir']).iterdir()), {'task.txt','candidate.py'})

    @classmethod
    def tearDownClass(cls):
        from swarm.runtime import write_json
        write_json(PROBES / 'cpu_probes.json', {'records':cls.results})
