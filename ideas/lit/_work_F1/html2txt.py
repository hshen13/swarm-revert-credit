import re,sys,html,io
src,dst=sys.argv[1],sys.argv[2]
x=open(src,encoding='utf-8',errors='replace').read()
x=re.sub(r'(?is)<(script|style|svg|head)\b.*?</\1>',' ',x)
# keep math alttext
x=re.sub(r'(?is)<math[^>]*alttext="([^"]*)"[^>]*>.*?</math>',lambda m:' $'+html.unescape(m.group(1))+'$ ',x)
x=re.sub(r'(?i)<(br|/p|/div|/h[1-6]|/tr|/li|/figcaption|/caption|/section)[^>]*>','\n',x)
x=re.sub(r'(?i)</t[dh]>',' | ',x)
x=re.sub(r'<[^>]+>','',x)
x=html.unescape(x)
x=re.sub(r'[ \t\r\f\v]+',' ',x)
x=re.sub(r'\n\s*\n+','\n',x)
open(dst,'w',encoding='utf-8').write(x)
print(dst,len(x))
