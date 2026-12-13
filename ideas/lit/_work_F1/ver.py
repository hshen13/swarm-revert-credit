import re,sys,io,subprocess,time,html
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
ids=sys.argv[1:]
for i in ids:
    out=f'abs_{i}.html'
    r=subprocess.run(['curl','-sS','-L','-m','60','-A','lit-screen/1.0',f'https://arxiv.org/abs/{i}','-o',out,'-w','%{http_code}'],capture_output=True,text=True)
    code=r.stdout.strip()
    try: x=open(out,encoding='utf-8',errors='replace').read()
    except: x=''
    def m(n):
        return [html.unescape(v) for v in re.findall(r'<meta name="citation_%s" content="([^"]*)"'%n,x)]
    t=m('title'); a=m('author'); d=m('date'); od=m('online_date')
    sub=re.search(r'\[Submitted on ([^\]]*)\]',x)
    com=re.search(r'<td class="tablecell comments[^"]*">(.*?)</td>',x,flags=re.S)
    print(i,code,'|',t[0] if t else '','|',a[0] if a else '','|',d[0] if d else '','|',(sub.group(1)[:120] if sub else ''),'|',re.sub(r'<[^>]+>|\s+',' ',com.group(1)).strip()[:200] if com else '')
    ab=m('abstract')
    if len(sys.argv)>0: print('   ABS:',(ab[0] if ab else '')[:1800]); print()
    time.sleep(1.5)
