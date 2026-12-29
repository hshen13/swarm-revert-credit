import json

def json_response(text):
    clean = text.strip()
    if clean.startswith("\x60\x60\x60") and clean.endswith("\x60\x60\x60"):
        _, _, clean = clean.partition("\n")
        clean = clean[:-3].strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None
