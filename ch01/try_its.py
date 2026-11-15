"""Try it yourself: three variations."""
from kiln.costs import Request, api_cost, owned_cost
print("== try1: halve the system prompt ==")
for s in (1800, 900):
    print(f"system {s}: ${api_cost(Request(system=s, calls=6)):.2f}")
print("== try2: a cheaper API tier ($0.40 in / $1.60 out) ==")
print(f"${api_cost(Request(calls=6), usd_in=0.4, usd_out=1.6):.2f}")
print("== try3: utilisation 0.15 versus 0.8 for the owned 4B ==")
for u in (0.15, 0.8):
    print(f"util {u}: ${owned_cost(Request(calls=6), tok_s=1600, utilisation=u):.2f}")
