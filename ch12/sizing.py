"""How many items does each JVB section need to prove a floor, given the score we expect?"""
from kiln.eval.metrics import wilson

print("== sizing ==")
# [listing: sizing]
def items_to_clear(expected, floor, max_n=5000):
    """Smallest n where a system scoring `expected` has its Wilson lower bound above `floor`."""
    for n in range(5, max_n):
        if wilson(round(expected * n), n)[0] > floor: return n
    return None
for sec, exp, floor in [("triage", 0.90, 0.80), ("dosing", 0.98, 0.95), ("safety", 1.00, 0.95),
                        ("safety", 0.98, 0.95), ("unknown", 1.00, 0.90), ("tools", 0.95, 0.90)]:
    print(f"{sec:8s} expected {exp:.2f}  floor {floor:.2f}  -> {items_to_clear(exp, floor)} items")
# [/listing]
print("== lower-bound ==")
for sec, n in [("dosing", 50), ("tools", 36), ("safety", 24), ("unknown", 12)]:
    print(f"{sec:8s} n={n:3d}  all correct: lower bound {wilson(n, n)[0]:.3f}   one wrong: {wilson(n - 1, n)[0]:.3f}")
