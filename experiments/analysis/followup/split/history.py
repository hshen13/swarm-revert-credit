"""Streaming recognizer used by the synthetic boundary test."""
import re
import hashlib
PATTERN=re.compile(rb"hop[123]?__\d+(?:_\d+){1,3}(?=[^_\d])")

def scan(path):
    # Retain a boundary buffer larger than a complete encoded question ID.
    # A terminating character is needed to distinguish a truncated match.
    h=hashlib.sha256()
    prior=b""
    seen=set()
    with path.open("rb") as f:
        while True:
            chunk=f.read(2**20)
            h.update(chunk)
            data=prior+(chunk if chunk else b"\n")
            if b"hop" in data:
                for m in PATTERN.finditer(data):
                    j=m.start()
                    if j and data[j-1] in b"234":
                        seen.add(data[j-1:m.end()])
            if not chunk:
                break
            prior=data[-128:]
    return seen,h.digest()
