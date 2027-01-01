"""Exit a private serving worker cleanly, retaining a failure code on any exception."""
import os,sys,traceback
from pathlib import Path
def main():
    which=sys.argv[1]
    assert which in ('replay','extra')
    d=Path(__file__).resolve().parent
    sys.path.insert(0,str(d/which))
    if which=='replay':
        from replay import main as run
    else:
        from gemma46 import main as run
    sys.argv=[which+'.py','gpu']
    run()
if __name__=='__main__':
    rc=1
    try:
        main()
        rc=0
    except BaseException:
        traceback.print_exc()
    finally:
        import multiprocessing as mp
        for child in mp.active_children():
            child.join(timeout=15)
            if child.is_alive():
                print('own worker did not exit after engine close',child.pid,flush=True)
                rc=1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
