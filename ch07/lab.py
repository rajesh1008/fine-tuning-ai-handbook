"""Chapter 7 lab: does the ranking survive a change of weights? A sensitivity sweep."""
import sys; sys.path.insert(0, "ch07")
import shortlist_eval as S
# [listing: sweep]
print("== sensitivity ==")
base = [n for _, n, _ in S.rank()[:3]]
for k in S.W:
    old = dict(S.W); S.W[k] += 0.2; tot = sum(S.W.values()); S.W.update({a: b / tot for a, b in S.W.items()})
    top = [n for _, n, _ in S.rank()[:3]]
    print(f"+0.2 on {k:9s}: top-3 {top}  {'same' if top == base else 'CHANGED'}")
    S.W.clear(); S.W.update(old)
# [/listing]
