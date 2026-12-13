import re,sys,io,subprocess,time,html,urllib.parse
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
# usage: adv.py name from to term1 [term2 ...]  (terms ANDed, abstract field)
name,fr,to=sys.argv[1:4]; terms=sys.argv[4:]
p={'advanced':'','classification-computer_science':'y','classification-physics_archives':'all','classification-include_cross_list':'include',
   'date-filter_by':'date_range','date-from_date':fr,'date-to_date':to,'date-date_type':'submitted_date','abstracts':'show','size':'200','order':'-announced_date_first'}
for k,t in enumerate(terms):
    p[f'terms-{k}-operator']='AND'; p[f'terms-{k}-term']=t; p[f'terms-{k}-field']='abstract'
url='https://arxiv.org/search/advanced?'+urllib.parse.urlencode(p)
out=f'adv_{name}.html'
r=subprocess.run(['curl','-sS','-L','-m','90','-A','lit-screen/1.0',url,'-o',out,'-w','%{http_code}'],capture_output=True,text=True)
x=open(out,encoding='utf-8',errors='replace').read()
tot=re.search(r'Showing [0-9,]+&ndash;[0-9,]+ of ([0-9,]+) results',x)
print('===',name,r.stdout.strip(),terms,'total',tot.group(1) if tot else '0')
for li in re.findall(r'<li class="arxiv-result">(.*?)</li>\s*(?=<li class="arxiv-result">|</ol>)',x,flags=re.S):
    i=re.search(r'arxiv.org/abs/([0-9.]+)',li)
    t=re.search(r'<p class="title is-5 mathjax">(.*?)</p>',li,flags=re.S)
    d=re.search(r'originally announced</span>\s*([^.<]*)',li)
    print((i.group(1) if i else '?'),'|',(d.group(1).strip() if d else ''),'|',re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>','',t.group(1)))).strip() if t else '')
