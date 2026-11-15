"""Failure injection: rank without the gates."""
import sys; sys.path.insert(0, "ch07")
import shortlist_eval as S
# [listing: inject]
# a stakeholder asks for "the biggest model we can run", and the gates are skipped
S.score = lambda c: {"size": c["params_b"]}
S.W.clear(); S.W["size"] = 1.0
print("== inject ==")
for s, n, bad in S.rank(use_gates=False)[:3]:
    print(f"{s:6.2f}  {n:24s} {'FAILS: ' + ', '.join(bad) if bad else 'passes gates'}")
# [/listing]
