import re

def allocation(text):
    last=text.strip().splitlines()
    if not last:return None
    valid=re.fullmatch(r'(?i)\s*(?:\*\*)?answer\s*:\s*(?:\*\*)?\s*[\[(]?\s*(\d{1,3})[\s,]+(\d{1,3})[\s,]+(\d{1,3})\s*[\])]?\s*(?:\*\*)?\.?\s*',last[-1])
    return [int(x) for x in valid.groups()] if valid else None
