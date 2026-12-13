import sys, time, urllib.request, xml.etree.ElementTree as ET, json
ids = [x.strip() for x in sys.argv[1].split(',') if x.strip()]
out = sys.argv[2] if len(sys.argv) > 2 else None
ns = {'a': 'http://www.w3.org/2005/Atom', 'x': 'http://arxiv.org/schemas/atom'}
res = []
for i in range(0, len(ids), 20):
    chunk = ids[i:i+20]
    url = 'http://export.arxiv.org/api/query?id_list=' + ','.join(chunk) + '&max_results=50'
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'lit-survey-script/0.1'})
            data = urllib.request.urlopen(req, timeout=60).read()
            break
        except Exception as e:
            print('retry', e, file=sys.stderr); time.sleep(5)
    root = ET.fromstring(data)
    for e in root.findall('a:entry', ns):
        idu = e.find('a:id', ns).text
        title = ' '.join((e.find('a:title', ns).text or '').split())
        authors = [a.find('a:name', ns).text for a in e.findall('a:author', ns)]
        pub = e.find('a:published', ns).text[:10] if e.find('a:published', ns) is not None else ''
        upd = e.find('a:updated', ns).text[:10] if e.find('a:updated', ns) is not None else ''
        com = e.find('x:comment', ns); jr = e.find('x:journal_ref', ns)
        r = dict(id=idu.split('/abs/')[-1], title=title, first_author=authors[0] if authors else '', n_authors=len(authors), last_author=authors[-1] if authors else '', published=pub, updated=upd, comment=(com.text if com is not None else ''), journal_ref=(jr.text if jr is not None else ''))
        res.append(r)
        print(json.dumps(r, ensure_ascii=False))
    time.sleep(3)
if out:
    with open(out, 'a', encoding='utf-8') as f:
        for r in res: f.write(json.dumps(r, ensure_ascii=False) + '\n')
