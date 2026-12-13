import sys, time, urllib.request, json
repos = [x.strip() for x in sys.argv[1].split(',') if x.strip()]
out = sys.argv[2]
for r in repos:
    url = 'https://api.github.com/repos/' + r
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'lit-survey-script/0.1', 'Accept': 'application/vnd.github+json'})
        resp = urllib.request.urlopen(req, timeout=40)
        d = json.loads(resp.read())
        rec = dict(query=r, full_name=d.get('full_name'), html_url=d.get('html_url'), license=(d.get('license') or {}).get('spdx_id'), pushed_at=d.get('pushed_at'), created_at=d.get('created_at'), stars=d.get('stargazers_count'), forks=d.get('forks_count'), open_issues=d.get('open_issues_count'), archived=d.get('archived'), default_branch=d.get('default_branch'), description=d.get('description'), size_kb=d.get('size'), remaining=resp.headers.get('X-RateLimit-Remaining'))
    except Exception as e:
        rec = dict(query=r, error=str(e))
    print(json.dumps(rec, ensure_ascii=False))
    with open(out, 'a', encoding='utf-8') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    time.sleep(0.5)
