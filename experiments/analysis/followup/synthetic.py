from pathlib import Path
import sys,os
sys.path.insert(0,str(Path("eval").resolve()))
from run_eval import Visible,single_batch,swarm_row,probe,BASE,check
from swarm.runtime import guarded,write_json

def main():
    from swarm.ours_a12 import resident_engine
    engine=resident_engine(BASE,async_scheduling=False,
                           logits_processors=["swarm.ours_a16_logits:FirstTokenProcessor"])
    try:
        q=Visible("musique:synthetic","Where was the founder of Luma born?",("Origins\nMira Chen founded Luma.","Biography\nMira Chen was born in Kyoto.","Events\nLuma opened in 1998."))
        result={"template":probe(engine.tokenizer),"stack":engine.stack}
        for mode,cap in [("direct",512),("default",1024),("thinking",1024)]:
            row=single_batch(engine,[q],mode,cap)[0]
            result[mode]={k:row[k] for k in ("cut","completion_tokens","parsable","seconds")}
            print("SYNTHETIC",mode,result[mode],flush=True)
        team=swarm_row(engine,q,False)
        result["base"]={k:team[k] for k in ("cut","completion_tokens","parsable","seconds","calls")}
        write_json(Path("results/probe/synthetic.json"),result)
        print("SYNTHETIC PASS",result["base"],flush=True)
    finally:
        engine.close()
if __name__=="__main__":guarded(main)
