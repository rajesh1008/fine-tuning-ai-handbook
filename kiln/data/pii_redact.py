"""PII detection and redaction for veterinary notes: patterns plus known entities (Chapter 9)."""
import re, hmac, hashlib, os

# [listing: patterns]
PATTERNS = {
    "email":    r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b",
    "phone":    r"(?:\+44\s?|\(?0)7\d{3}\)?\s?\d{3}\s?\d{3}",
    "postcode": r"\b[A-Z]{1,2}\d{1,2}[A-Z]?\s\d[A-Z]{2}\b",
    "chip":     r"\b\d{15}\b",
    "account":  r"\bJVP-\d{6}\b",
    "address":  r"\b\d{1,3} [A-Z][a-z]+ (?:Road|Lane|Street|Avenue|Way)(?:, [A-Z][a-z]+)?",
}
# [/listing]

class Redactor:
    # [listing: redactor]
    def __init__(self, known_names=(), strategy="mask", salt=None):
        self.rx = {k: re.compile(v) for k, v in PATTERNS.items()}
        names = sorted({n for full in known_names for n in (full, full.split()[-1])}, key=len, reverse=True)
        self.rx["name"] = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b") if names else None
        self.strategy, self.salt = strategy, (salt or os.environ.get("KILN_PII_SALT", "demo-salt")).encode()

    def find(self, text):
        hits = [(m.start(), m.end(), k) for k, rx in self.rx.items() if rx for m in rx.finditer(text)]
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        keep, end = [], -1
        for s, e, k in hits:                      # drop spans nested inside a longer one
            if s >= end: keep.append((s, e, k)); end = e
        return keep
    # [/listing]

    # [listing: replace]
    def token(self, kind, value):
        if self.strategy == "mask": return f"[{kind.upper()}]"
        digest = hmac.new(self.salt, value.encode(), hashlib.sha256).hexdigest()[:6]
        return f"[{kind.upper()}_{digest}]"       # same value -> same pseudonym, across the dataset

    def redact(self, text):
        out, last, found = [], 0, self.find(text)
        for s, e, k in found:
            out += [text[last:s], self.token(k, text[s:e])]; last = e
        return "".join(out) + text[last:], found
    # [/listing]

def score(redactor, rows, truth):
    """Recall per PII type: a planted value counts as caught if no part of it survives redaction."""
    caught, total = {}, {}
    for r in rows:
        red, _ = redactor.redact(r["note"])
        for kind, value in truth.get(r["visit_id"], []):
            if value not in r["note"]: continue
            total[kind] = total.get(kind, 0) + 1
            core = value.split()[-1] if kind == "name" else value
            caught[kind] = caught.get(kind, 0) + (core not in red)
    return {k: (caught.get(k, 0), total[k]) for k in sorted(total)}
