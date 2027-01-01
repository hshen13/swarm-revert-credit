"""Synthetic directory permission smoke test. No model, external inputs or labels."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import bundle72 as b
from bundle72 import c
from custody69 import digest,archive

def trial():
    with TemporaryDirectory() as name:
        root=Path(name).resolve()/'blocks'
        root.mkdir(mode=0o700)
        p=digest('scripted-policy')
        keys,refs,pins=[],[],[]
        for i,protocol in enumerate(('natural','fixed')):
            key=dict(policy=p,index=0,plan=digest(['synthetic',protocol]),protocol=protocol)
            keys.append(key)
            blob={'meta':dict(plan=key['plan'],protocol=protocol,policy_pin=p)}
            base=dict(fixture=p,block=blob)
            extra={'base':digest(blob)}
            ticket=archive.save(root,i,key,base,extra,simulation=True)
            refs.append(ticket['receipt'])
            pins.append(digest(ticket))
        plan=dict(version=66,simulation=True,source=c.INVENTORY_SOURCE,keys=keys,
                  split=digest('synthetic-split'),design=digest('synthetic-design'),
                  policies=[dict(policy=p,activation=digest('fake'),arm='S',seed=1)],
                  upper=dict(assigned=7,blocks=2,base_calls=20,new=6,calls=26,completion_tokens=100))
        store=root.parent/'archive.bin'
        kwargs=dict(simulation=True,plan_pin=digest(plan),manifest_pin=digest(refs),tickets_pin=digest(pins))
        index=b.pack(root,store,plan,refs,pins,**kwargs)
        def open_reader():
            return b.reader(store,plan,refs,pins,index=index,index_pin=digest(index),**kwargs)
        if open_reader().verify_all()!=2:raise RuntimeError('control failed')
        if os.name!='posix':
            print('permissions test requires POSIX')
            return
        assert store.stat().st_mode & 0o777 == 0o600
        store.chmod(0o644)
        try:
            try:open_reader()
            except ValueError as exc:
                if 'insecure' not in str(exc):raise
            else:raise RuntimeError('readable simulated pack accepted')
        finally:store.chmod(0o600)
        assert open_reader().verify_all()==2
        print('PASS: synthetic pack accepted when private, rejected at 0644, reaccepted at 0600')

if __name__=='__main__':trial()
