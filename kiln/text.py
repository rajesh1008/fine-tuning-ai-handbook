"""Classical NLP tools for Chapter 3, written out so nothing is hidden."""
import math, re
from collections import Counter

STOP = set("a an the and or of to in on for with is was are be been it this that at by from as "
           "has have had his her their its no not nor yet since".split())
STOP_SAFE = STOP - {"no", "not", "nor", "since"}          # keep negation and time cues

def normalise(text):
    t = text.lower()
    t = re.sub(r"(\d+)\s*yo\b", r"\1 yo", t)
    return t

def tokenise(text):
    """Words, numbers with units, and hyphenated drug names stay whole."""
    return re.findall(r"[a-z]+(?:-[a-z]+)*|\d+(?:\.\d+)?[a-z/%]*|[><]", normalise(text))

SUFFIXES = ["ational", "ation", "ness", "ing", "edly", "ed", "ies", "es", "s", "ly"]
def stem(w):
    """A deliberately crude suffix stripper: enough to show what stemming does and breaks."""
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 3:
            return w[: -len(s)] + ("y" if s == "ies" else "")
    return w

LEMMAS = {"vomited": "vomit", "vomiting": "vomit", "ate": "eat", "eating": "eat",
          "gums": "gum", "breathing": "breathe", "limping": "limp", "seizures": "seizure"}
def lemma(w): return LEMMAS.get(w, w)

def pipeline(text, stops=STOP_SAFE, stemmer=None):
    toks = [t for t in tokenise(text) if t not in stops]
    return [stemmer(t) for t in toks] if stemmer else toks

def negation_scope(tokens, window=3):
    """Mark up to `window` tokens after a negator as NEG_x, a classic trick for bag-of-words."""
    out, k = [], 0
    for t in tokens:
        if t in ("no", "not", "denies"): k = window; out.append(t); continue
        out.append("NEG_" + t if k > 0 else t); k -= 1
    return out

class TfIdf:
    """TF-IDF from the formula: tf = raw count, idf = ln((1+N)/(1+df)) + 1, rows L2-normalised.
    Those are scikit-learn's defaults, so the two can be compared exactly."""
    def fit(self, docs):
        self.vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
        df = Counter(w for d in docs for w in set(d))
        n = len(docs)
        self.idf = [math.log((1 + n) / (1 + df[w])) + 1 for w in self.vocab]
        return self

    def transform(self, docs):
        rows = []
        for d in docs:
            tf = Counter(w for w in d if w in self.vocab)
            v = {self.vocab[w]: c * self.idf[self.vocab[w]] for w, c in tf.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            rows.append({i: x / norm for i, x in v.items()})
        return rows
