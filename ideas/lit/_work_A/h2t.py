import sys,re,html
from html.parser import HTMLParser
class P(HTMLParser):
    def __init__(s):
        super().__init__(); s.out=[]; s.skip=0; s.inmath=0
    def handle_starttag(s,t,a):
        a=dict(a)
        if t in('script','style','nav','footer','button'): s.skip+=1
        if t=='math':
            s.inmath+=1
            alt=a.get('alttext')
            if alt: s.out.append(' $'+alt+'$ ')
        if t in('p','div','section','tr','li','br','figure','figcaption','table','h1','h2','h3','h4','h5','h6'): s.out.append('\n')
        if t in('h1','h2','h3','h4','h5','h6'): s.out.append('#### ')
        if t in('td','th'): s.out.append(' | ')
    def handle_endtag(s,t):
        if t in('script','style','nav','footer','button'): s.skip=max(0,s.skip-1)
        if t=='math': s.inmath=max(0,s.inmath-1)
        if t in('p','tr','h1','h2','h3','h4','h5','h6','li','figcaption'): s.out.append('\n')
    def handle_data(s,d):
        if s.skip or s.inmath: return
        s.out.append(d)
p=P(); p.feed(open(sys.argv[1],encoding='utf-8',errors='replace').read())
t=''.join(p.out)
t=re.sub(r'[ \t\xa0]+',' ',t); t=re.sub(r'\n\s*\n+','\n',t)
open(sys.argv[2],'w',encoding='utf-8').write(t)
print(sys.argv[2],len(t))
