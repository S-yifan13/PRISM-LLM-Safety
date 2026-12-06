import re
import hashlib
import unicodedata
from typing import Any, Dict

def _canonicalize(text: str) -> str:
    t = unicodedata.normalize('NFKC', text)
    t = t.replace('\r\n', '\n').replace('\r', '\n')
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def _get_id(item: Dict[str, Any]) -> str | None:
    for k in ('id', 'sample_id', 'uuid'):
        v = item.get(k)
        if v is not None and str(v).strip() != "":
            return str(v)
    return None

def sample_key(item: Dict[str, Any]) -> str:
    sid = _get_id(item)
    if sid is not None:
        return sid
    p = _canonicalize(str(item.get('prompt', '') or item.get('query', '')))
    r = _canonicalize(str(item.get('response', '')))
    if p:
        return p
    return r
