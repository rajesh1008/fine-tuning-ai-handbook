from kiln.text import tokenise, TfIdf
from kiln.juniper import load
print("== try1: vocabulary size with and without numbers ==")
docs = [tokenise(r["text"]) for r in load("train")]
print(len(TfIdf().fit(docs).vocab), len(TfIdf().fit([[w for w in d if not w[0].isdigit()] for d in docs]).vocab))
print("== try2: most frequent bigrams ==")
from collections import Counter
print(Counter(b for d in docs for b in zip(d, d[1:])).most_common(5))
print("== try3: notes longer than 30 tokens ==")
print(sum(len(d) > 30 for d in docs), "of", len(docs))
