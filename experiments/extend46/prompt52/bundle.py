"""Stage only synthetic public views, routing and the response rules. Never package grading keys."""
import json,sys,zlib
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
D=Path(__file__).resolve().parent
E=D.parent
sys.path.insert(0,str(E/"relay52"))
from prepare import prepare

def write(file,data):
    target=D/file
    if target.exists():assert target.read_bytes()==data
    else:
        with target.open("xb") as stream:stream.write(data)
    print(file,len(data),sha256(data).hexdigest())

if __name__=="__main__":
    smoke=json.loads((E/"relay52/SMOKE.json").read_bytes())
    assert smoke["seal"]=="c3aaf64b7dfe8e0df5d87a4284898a36cda4c079503068ccd62c26e9a9b91156"
    raw=(E/"relay51/test_fixture.py").read_bytes()
    assert sha256(raw).hexdigest()==smoke["source"]["test_fixture.py"]
    code=raw[raw.index(b'CODE = r"'):raw.index(b'def assert_layout(')]
    write("policy.py",b'"""Verbatim scripted policy from the verified development fixture."""\nimport re\n'+code)
    with TemporaryDirectory() as work:
        public=Path(work)/"public"
        report=prepare(public,Path(work)/"private")
        assert report["commitment"]==smoke["commitment"]
        content={k:(public/k).read_text(encoding="utf-8") for k in ("views.json","routing.json","input.json")}
        write("visible.z",zlib.compress(json.dumps(content,ensure_ascii=False).encode(),9))
