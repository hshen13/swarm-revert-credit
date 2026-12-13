import re,sys,io,subprocess,time,html,urllib.parse
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
# usage: srch.py name "query" [searchtype=abstract|all|title] [size]
name,q=sys.argv[1],sys.argv[2]
st=sys.argv[3] if len(sys.argv)>3 else 'abstract'
size=sys.argv[4] if len(sys.argv)>4 else '50'
url='https://arxiv.org/search/?'+urllib.parse.urlencode({'query':q,'searchtype':st,'abstracts':'show','order':'-announced_date_first','size':size})
out=f's_{name}.html'
r=subprocess.run(['curl','-sS','-L','-m','60','-A','lit-screen/1.0',url,'-o',out,'-w','%{http_code}'],capture_output=True,text=True)
x=open(out,encoding='utf-8',errors='replace').read()
print('===',name,r.stdout.strip(),q)
for li in re.findall(r'<li class="arxiv-result">(.*?)</li>\s*(?=<li class="arxiv-result">|</ol>)',x,flags=re.S):
    i=re.search(r'arxiv.org/abs/([0-9.]+)',li)
    t=re.search(r'<p class="title is-5 mathjax">(.*?)</p>',li,flags=re.S)
    d=re.search(r'Submitted</span>\s*([^;]*);',li)
    a=re.search(r'<a href="/a/[^"]*">([^<]*)</a>',li)
    print((i.group(1) if i else '?'),'|',(d.group(1).strip() if d else ''),'|',(html.unescape(a.group(1)) if a else ''),'|',re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>','',t.group(1)))).strip() if t else '')
