import sys, urllib.request, xml.etree.ElementTree as ET
ids = sys.argv[1]
ns = {'a': 'http://www.w3.org/2005/Atom', 'x': 'http://arxiv.org/schemas/atom'}
url = 'http://export.arxiv.org/api/query?id_list=' + ids + '&max_results=50'
data = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'lit-survey-script/0.1'}), timeout=60).read()
for e in ET.fromstring(data).findall('a:entry', ns):
    print('##', e.find('a:id', ns).text.split('/abs/')[-1], '|', ' '.join(e.find('a:title', ns).text.split()), '|', e.find('a:author', ns).find('a:name', ns).text, '|', e.find('a:published', ns).text[:10])
    c = e.find('x:comment', ns)
    print('comment:', c.text if c is not None else '')
    print(' '.join(e.find('a:summary', ns).text.split()))
    print()
