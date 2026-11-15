"""Normalisation and content filters for free-text notes (Chapter 9)."""
import re, html, unicodedata

MOJIBAKE = re.compile("[\u00c2\u00c3\u00e2][\u0080-\u00bf\u20ac\u201a-\u201e\u2018-\u201d\u2122\u0153\u0161]")

# [listing: normalise]
def fix_mojibake(s):
    """Undo UTF-8 text that was decoded as Windows-1252 ('â€™' -> '’'), only if it helps."""
    if not MOJIBAKE.search(s): return s
    try: fixed = s.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError): return s
    return fixed if len(MOJIBAKE.findall(fixed)) < len(MOJIBAKE.findall(s)) else s

def normalise(s):
    s = fix_mojibake(s)
    s = re.sub(r"</p>\s*<p>", " ", s); s = re.sub(r"<[^>]+>", " ", s)   # drop markup
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s).replace("\u2019", "'").replace("\u2013", "-")
    return re.sub(r"\s+", " ", s).strip()
# [/listing]

BOILERPLATE = [r"^booster vaccination given\.", r"^nail clip performed\.", r"^weight check only\."]
# [listing: filters]
def content_filter(s):
    """Return None to keep a note, or the reason it is dropped."""
    if len(s) < 25: return "too short"
    if any(re.search(p, s, re.I) for p in BOILERPLATE): return "boilerplate"
    if not re.search(r"\b(dog|cat|rabbit)\b", s, re.I): return "no patient"
    if sum(c.isalpha() for c in s) / len(s) < 0.6: return "not prose"
    return None
# [/listing]
