# cross-check every record against the saved arXiv API responses (title, first author, published date)
import re, json, glob, io, sys
api = {}
for fn in glob.glob('*.xml'):
    s = io.open(fn, encoding='utf-8', errors='replace').read()
    for e in re.findall(r'<entry>(.*?)</entry>', s, re.S):
        g = lambda t: (re.search(r'<%s[^>]*>(.*?)</%s>' % (t, t), e, re.S) or [None, ''])[1].strip()
        i = re.sub(r'v\d+$', '', g('id').split('/abs/')[-1])
        au = re.findall(r'<name>(.*?)</name>', e)
        api[i] = (re.sub(r'\s+', ' ', g('title')), au[0].strip() if au else '', g('published')[:10])
bad = 0
for line in io.open('../A_records.jsonl', encoding='utf-8'):
    r = json.loads(line)
    if r['id'] not in api:
        print('NOT IN API CACHE', r['id']); bad += 1; continue
    t, a, d = api[r['id']]
    norm = lambda x: re.sub(r'[^a-z0-9]', '', x.lower().replace('ö', 'o').replace('$π$', 'pi').replace('\\"o','o'))
    if norm(t) != norm(r['title']): print('TITLE', r['id'], '|', t, '|', r['title']); bad += 1
    if norm(a) != norm(r['first_author']): print('AUTHOR', r['id'], '|', a, '|', r['first_author']); bad += 1
    if d != r['date']: print('DATE', r['id'], d, r['date']); bad += 1
print('mismatches:', bad)
