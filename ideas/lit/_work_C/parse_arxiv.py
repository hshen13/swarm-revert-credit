import re,sys,io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
x=open(sys.argv[1],encoding='utf-8').read()
n=int(sys.argv[2]) if len(sys.argv)>2 else 1500
for e in re.findall(r'<entry>(.*?)</entry>',x,flags=re.S):
    def g(t):
        m=re.search(r'<%s[^>]*>(.*?)</%s>'%(t,t),e,flags=re.S)
        return re.sub(r'\s+',' ',m.group(1)).strip() if m else ''
    au=re.findall(r'<name>(.*?)</name>',e)
    print(g('id'),'|',g('title'),'|',au[:3],len(au),'|',g('published'),'|',g('arxiv:comment'),'|',g('arxiv:journal_ref'))
    print('   ',g('summary')[:n])
    print()
