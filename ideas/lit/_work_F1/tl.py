import re,sys,io,glob
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
seen=set()
for f in sys.argv[1:]:
    x=open(f,encoding='utf-8').read()
    print('=== ',f)
    for e in re.findall(r'<entry>(.*?)</entry>',x,flags=re.S):
        def g(t):
            m=re.search(r'<%s[^>]*>(.*?)</%s>'%(t,t),e,flags=re.S)
            return re.sub(r'\s+',' ',m.group(1)).strip() if m else ''
        i=g('id').split('/abs/')[-1]
        if i in seen: continue
        seen.add(i)
        au=re.findall(r'<name>(.*?)</name>',e)
        print(i,'|',g('published')[:10],'|',(au[0] if au else ''),'|',g('title'))
