import re,sys,io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
for f in sys.argv[1:]:
    x=open(f,encoding='utf-8').read()
    print('=====',f)
    for e in re.findall(r'<entry>(.*?)</entry>',x,flags=re.S):
        def g(t):
            m=re.search(r'<%s[^>]*>(.*?)</%s>'%(t,t),e,flags=re.S)
            return re.sub(r'\s+',' ',m.group(1)).strip() if m else ''
        au=re.findall(r'<name>(.*?)</name>',e)
        print(g('id').replace('http://arxiv.org/abs/',''),'|',g('published')[:10],'|',g('title'),'|',au[0] if au else '')
