"""Select official training examples without consulting answer columns. Target evaluation is unchanged."""
from pathlib import Path
import json,sys,random,itertools,hashlib,re
from collections import Counter
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent
QA=D.parent
SRC=QA.parent.parent
assert Path(sys.argv[1]).resolve()==SRC
sys.path.insert(0,str(QA))
from build import Index,normalize,parse,pin,lines,save
from clean_io import sha
HUB=(Path(__import__('os').environ['EWR_HUB'])/'datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor')
DATA={'hotpot':[(HUB/'train-00000-of-00002.parquet','76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68'),
                (HUB/'train-00001-of-00002.parquet','713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f')],
      'wiki':[((Path(__import__('os').environ['EWR_SCRATCH'])/'fit36/train.parquet'),'a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52')]}
def read(p):return json.loads(p.read_bytes())
def grams(s):
    w=normalize(s).split()
    return {tuple(w[i:i+8]) for i in range(len(w)-7)}
def export(p,rows):
    b=b''.join((json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode() for x in rows)
    if p.exists():assert p.read_bytes()==b
    else:p.write_bytes(b)
def main():
    qix,bix=Index(),Index()
    ids,titles,parts=set(),set(),set()
    def add(item,strict):
        ids.add(item['id'].split(':')[-1])
        qix.add(normalize(item['question']))
        for z in item['evidence']:
            title,sep,b=z.partition('\n')
            assert sep
            bix.add(normalize(b))
            if strict:
                if normalize(title):titles.add(normalize(title))
                parts.update(grams(b))
    active={}
    for ds in ('hotpot','wiki'):
        src=QA/'inputs'/ds/'items.json'
        assert sha(src)==read(QA/'inputs'/ds/'receipt.json')['items_sha256']
        active[ds]=read(src)
        for item in active[ds]:add(item,True)
    for f in ('held','dev','train'):
        for x in lines(QA.parent/'clean_qa_20261221/plan/clean'/(f+'.inputs.jsonl')):add(x,True)
    for ds in ('musique','hotpot','a27/hotpot'):
        for f in ('train','dev','test'):
            for x in lines(SRC/'data'/ds/(f+'.jsonl')):add(x,False)
    for ds,files in DATA.items():
        plan=D/'stratified'/ds/'plan/clean'
        plan.mkdir(parents=True,exist_ok=True)
        uid='id' if ds=='hotpot' else '_id'
        candidates=[]
        for j,(path,h) in enumerate(files):
            assert sha(path)==h
            values=pq.read_table(path,columns=[uid]).column(0).to_pylist()
            candidates.extend((pin('fit36/v1/'+ds+'/'+k),j,i,k) for i,k in enumerate(values))
        assert len(candidates)==len(set(k for _,_,_,k in candidates))
        candidates.sort()
        contexts=[pq.read_table(p,columns=[uid,'question','context','supporting_facts','type']) for p,_ in files]
        population=Counter()
        for tab in contexts:population.update(tab.column('type').to_pylist())
        def quotas(n):
            div=sum(population.values())
            counts={t:n*v//div for t,v in population.items()}
            for t in sorted(population,key=lambda t:(-(n*population[t]%div),t))[:n-sum(counts.values())]:counts[t]+=1
            return counts
        wanted=[quotas(128),quotas(50)]
        print(ds,'quotas',population,wanted,flush=True)
        selected=[];skipped=Counter();metadata=[]
        for _,j,i,k in candidates:
            if k in ids:skipped['id']+=1;continue
            row=contexts[j].slice(i,1).to_pylist()[0]
            target=wanted[int(len(selected)>=128)]
            if target[row['type']]==0:skipped['quota']+=1;continue
            key,q,docs,support,kind=parse(row,ds)
            assert key==ds+':'+k
            if len(support)<2 or '' in support:skipped['support']+=1;continue
            if qix.hit(normalize(q)):skipped['question']+=1;continue
            pairs=[x.split('\n',1) for x in docs]
            if any(normalize(t) in titles for t,_ in pairs):skipped['title']+=1;continue
            if any(grams(b)&parts for _,b in pairs):skipped['substring']+=1;continue
            if any(bix.hit(normalize(b)) for _,b in pairs):skipped['body']+=1;continue
            random.Random(int(pin('fit36/order/'+key),16)).shuffle(docs)
            item=dict(id=key,question=q,evidence=docs)
            target[kind]-=1
            selected.append(item)
            metadata.append((j,i,kind))
            add(item,True)
            if len(selected)==178:break
        del contexts
        assert len(selected)==178,(ds,len(selected),skipped)
        train,dev=selected[:128],selected[128:]
        split={name:[x['id'] for x in seq] for name,seq in [('train',train),('dev',dev),('held',active[ds])]}
        save(plan/'split.json',split)
        export(plan/'train.inputs.jsonl',train)
        export(plan/'dev.inputs.jsonl',dev)
        # No evaluation answers are read. No development answers are used.
        cols=[pq.read_table(p,columns=[uid,'answer']) for p,h in files]
        labels=[]
        for x,(j,i,_) in zip(train,metadata[:128],strict=True):
            y=cols[j].slice(i,1).to_pylist()[0]
            assert x['id']==ds+':'+y[uid] and type(y['answer'])==str and y['answer'].strip()
            labels.append(dict(id=x['id'],answers=[y['answer']]))
        export(plan/'train.labels.jsonl',labels)
        audit=dict(dataset=ds,revision='1908d6afbbead072334abe2965f91bd2709910ab' if ds=='hotpot' else '612bc5039a457880d9e7d84c3b0a4cf154b70e4f',
                   raw_sha256=[h for p,h in files],rows=metadata,skipped=skipped,training_types=Counter(x[2] for x in metadata[:128]),
                   order=pin('\n'.join(split['train'])),yes_no=sum(y['answers'][0].strip().lower() in ('yes','no') for y in labels),
                   official_counts=population,total=len(candidates),held_inputs=sha(QA/'inputs'/ds/'items.json'),
                   files_sha256={name:sha(plan/name) for name in ['split.json','train.inputs.jsonl','dev.inputs.jsonl','train.labels.jsonl']})
        save(plan/'split_audit.json',audit)
        print(ds,audit['total'],audit['training_types'],audit['yes_no'],skipped,sha(plan/'split_audit.json'),flush=True)
if __name__=='__main__':main()
