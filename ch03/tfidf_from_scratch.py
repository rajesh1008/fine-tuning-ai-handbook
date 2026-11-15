"""Chapter 3: TF-IDF from the formula, checked against scikit-learn to 1e-12."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from kiln.text import TfIdf, tokenise
from kiln.juniper import load
docs = [r["text"] for r in load("train")[:300]]
# [listing: check]
toks = [tokenise(d) for d in docs]
mine = TfIdf().fit(toks)
rows = mine.transform(toks)
sk = TfidfVectorizer(tokenizer=tokenise, lowercase=False, token_pattern=None).fit(docs)
X = sk.transform(docs).toarray()
order = [sk.vocabulary_[w] for w in mine.vocab]            # align column orders
M = np.zeros_like(X)
for i, r in enumerate(rows):
    for j, v in r.items(): M[i, order[j]] = v
print("== tfidf-check ==")
print(f"vocab {len(mine.vocab)}  max |mine - sklearn| = {np.abs(M - X).max():.2e}")
# [/listing]
idf = dict(zip(mine.vocab, mine.idf))
print("== idf ==")
for w in ["called", "dog", "vomiting", "ibuprofen", "collapsed", "cefovecin"]:
    print(f"{w:10s} idf {idf.get(w, float('nan')):.3f}")
