"""Chapter 3: one note through tokenising, stop words, stemming, lemmas and rule-based NER."""
import re
from kiln.text import tokenise, stem, lemma, STOP, STOP_SAFE, negation_scope
from kiln.juniper import DRUGS, SPECIES

note = "Mrs Patel called: 13yo Cavalier King Charles Spaniel dog, not eating, no vomiting, pale gums, currently on meloxicam."
# [listing: tokens]
toks = tokenise(note)
print("== tokens ==")
print(toks)
print("stems :", [stem(t) for t in toks if t not in STOP_SAFE])
print("lemmas:", [lemma(t) for t in toks if t not in STOP_SAFE])
# [/listing]
# [listing: stops]
print("== stops ==")
print("aggressive:", [t for t in toks if t not in STOP])
print("safe      :", [t for t in toks if t not in STOP_SAFE])
print("neg-scope :", negation_scope([t for t in toks if t not in STOP_SAFE]))
# [/listing]
# [listing: ner]
BREEDS = sorted({b for bs in SPECIES.values() for b in bs}, key=len, reverse=True)
PATTERNS = [("DRUG", r"\b(" + "|".join(map(re.escape, DRUGS)) + r")\b"),
            ("BREED", r"\b(" + "|".join(map(re.escape, BREEDS)) + r")\b"),
            ("AGE", r"\b\d+yo\b"), ("PERSON", r"\b(?:Mrs|Mr|Ms|Dr) [A-Z][a-z']+\b")]
def ner(text):
    return [(lab, m.group()) for lab, p in PATTERNS for m in re.finditer(p, text)]
print("== ner ==")
print(ner(note))
# [/listing]
