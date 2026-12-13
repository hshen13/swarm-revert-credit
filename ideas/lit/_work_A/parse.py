import re,sys,json
s=open(sys.argv[1],encoding='utf-8').read()
full = len(sys.argv)>2 and sys.argv[2]=='full'
for e in re.findall(r'<entry>(.*?)</entry>',s,re.S):
    g=lambda t:(re.search(r'<%s[^>]*>(.*?)</%s>'%(t,t),e,re.S) or [None,''])[1].strip().replace('\n',' ')
    au=re.findall(r'<name>(.*?)</name>',e)
    c=re.search(r'<arxiv:comment[^>]*>(.*?)</arxiv:comment>',e,re.S)
    j=re.search(r'<arxiv:journal_ref[^>]*>(.*?)</arxiv:journal_ref>',e,re.S)
    cat=re.findall(r'<category term="([^"]+)"',e)
    print('##',g('id'),'|',g('published')[:10],'| upd',g('updated')[:10],'|',re.sub(r'\s+',' ',g('title')),'|',au[0] if au else None,'(+%d)'%(len(au)-1),'|',cat[:3])
    print('   COMMENT:',re.sub(r'\s+',' ',c.group(1)) if c else None,'| JREF:',j.group(1) if j else None)
    sm=re.sub(r'\s+',' ',g('summary'))
    print('   ',sm if full else sm[:500])
    print()
