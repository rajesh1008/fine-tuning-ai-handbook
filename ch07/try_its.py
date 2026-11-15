import sys; sys.path.insert(0, "ch07")
import shortlist_eval as S
print("== try1: a 12 GB card ==")
S.GPU_GB = 12; print([n for _, n, _ in S.rank()[:5]]); S.GPU_GB = 24
print("== try2: require 64k context ==")
old = S.gates
S.gates = lambda c: {**old(c), "context >= 64k": c["context_k"] >= 64}
print([n for _, n, _ in S.rank()[:5]]); S.gates = old
print("== try3: openness weighted 0.5 ==")
S.W["openness"] = 0.5; print([n for _, n, _ in S.rank()[:3]])
