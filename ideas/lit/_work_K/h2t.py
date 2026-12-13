import sys,re,html,urllib.request,time,os
sys.stdout.reconfigure(encoding="utf-8",errors="replace")
UA={"User-Agent":"bibcheck/0.1 (reference verification script)"}
for i in sys.argv[1:]:
    f="html/%s.html"%i
    if not os.path.exists(f) or os.path.getsize(f)<5000:
        try:
            req=urllib.request.Request("https://arxiv.org/html/"+i,headers=UA)
            t=urllib.request.urlopen(req,timeout=90).read().decode("utf-8","replace")
        except Exception as e:
            print(i,"FAIL",e); continue
        open(f,"w",encoding="utf-8").write(t); time.sleep(3)
    t=open(f,encoding="utf-8").read()
    t=re.sub(r"(?s)<(script|style|annotation)[^>]*>.*?</\1>"," ",t)
    t=re.sub(r"(?s)<math[^>]*alttext=\"([^\"]*)\"[^>]*>.*?</math>",lambda m:" $"+m.group(1)+"$ ",t)
    t=re.sub(r"<(/p|/div|br|/h\d|/li|/tr)[^>]*>","\n",t)
    t=re.sub(r"<[^>]+>"," ",t); t=html.unescape(t)
    t=re.sub(r"[ \t]+"," ",t); t=re.sub(r"\n\s*\n+","\n",t)
    open("txt/%s.txt"%i,"w",encoding="utf-8").write(t)
    print(i,len(t))
