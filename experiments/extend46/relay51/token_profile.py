"""CPU development diagnostic. Use pinned local tokenizers, no model generation."""
from pathlib import Path
from collections import defaultdict
import os,json,hashlib,sys
from fixture import _layout

def profile(tok,word):
    templates=["{}", " {}", "VALUE: {}", "ANSWER: {}", "Depot {} uses carrier",
               "Carrier {} delivers to harbor", "assigned to depot {}.", "assigned to depot {} on",
               "uses carrier {}.", "delivers to harbor {}.", "TITLE: {}\n", "{}\nThe shipment"]
    texts=[s.format(word) for s in templates]
    out=tok(texts,add_special_tokens=False)["input_ids"]
    assert all(tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==txt
               for txt,ids in zip(texts,out,strict=True))
    return tuple(map(len,out))

def inspect(tokenizers,family):
    words=_layout(family)[0]
    groups=defaultdict(list)
    for k,word in enumerate(words):
        groups[tuple(profile(t,word) for t in tokenizers)].append(k)
    signatures={i:key for key,entries in groups.items() for i in entries}
    ranked=sorted(groups.values(),key=lambda js:(-len(js),js))
    chosen=ranked[0]
    indices=[*range(9),11]
    # Reserve ten codes (including the unrelated alternative), then two source headings.
    target=indices+[12,13]
    src=chosen[:len(target)]
    if len(src)!=len(target):
        raise ValueError("too few words with identical joint tokenization lengths")
    order=list(range(len(words)))
    for i,j in zip(target,src,strict=True):
        pos=order.index(j)
        order[i],order[pos]=order[pos],order[i]
    assert sorted(order)==list(range(len(words))) and len({signatures[order[k]] for k in target})==1
    return dict(family=family,permutation=order,matched=signatures[src[0]],pool_size=len(chosen),
        unbalanced_value_lengths=[[signatures[i][t][2] for i in indices] for t in range(len(tokenizers))],
        unbalanced_answer_lengths=[[signatures[i][t][3] for i in [6,7,8]] for t in range(len(tokenizers))])

def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    from swarm.runtime import snapshot
    from swarm.ours_a13 import QWEN
    from transformers import AutoTokenizer
    roots=[Path(snapshot(QWEN)),Path("/workspace/.hf_home/hub/models--openbmb--MiniCPM5-2B/snapshots/42433e90dad95123ab87729fd7011e7110629556")]
    assert [p.name for p in roots]==["c202236235762e1c871ad0ccb60c8ee5ba337b9a","42433e90dad95123ab87729fd7011e7110629556"]
    toks=[AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False) for p in roots]
    d=Path(__file__).resolve().parent
    rec=dict(scope="Development fixtures only. Token counts, no scores or model predictions.",
        sources={f:hashlib.sha256((d/f).read_bytes()).hexdigest() for f in ("fixture.py","token_profile.py")},
        tokenizers=[dict(revision=p.name,sha256=hashlib.sha256((p/"tokenizer.json").read_bytes()).hexdigest()) for p in roots],
        families=[inspect(toks,i) for i in range(4)])
    out=d/"token_profile.json"
    raw=(json.dumps(rec,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    if out.exists():assert out.read_bytes()==raw
    else:
        with out.open("xb") as f:f.write(raw)
    print(hashlib.sha256(raw).hexdigest())
    for entry in rec["families"]:print({k:v for k,v in entry.items() if k!="permutation"})

if __name__=="__main__":main()
