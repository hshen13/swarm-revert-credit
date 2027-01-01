"""Synthetic directory permission smoke test. No model, external inputs or labels."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import custody69 as c
from custody69 import digest,archive

def trial():
    with TemporaryDirectory() as name:
        root=Path(name).resolve()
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
        def open_reader():
            return c.reader(root,plan,refs,pins,simulation=True,
                            plan_pin=digest(plan),manifest_pin=digest(refs),tickets_pin=digest(pins))
        original=open_reader()
        if original.verify_all()!=2:raise RuntimeError('control failed')
        if os.name!='posix':
            print('permissions test requires POSIX')
            return
        for target,mode,private in ((archive._path(root,1),0o755,0o700),
                                    (archive._path(root,0)/'commit.json',0o644,0o600)):
            target.chmod(mode)
            try:
                try:open_reader()
                except ValueError as e:
                    if 'insecure' not in str(e):raise
                else:raise RuntimeError('unprotected fixture accepted')
            finally:target.chmod(private)
            if open_reader().verify_all()!=2:raise RuntimeError('private fixture rejected')
        print('checked two simulated blocks, rejected public directory and public ticket')

if __name__=='__main__':trial()
