"""Failure injection: forget the instruction tax and the agentic multiplier,
which is how most first business cases are written."""
from kiln.costs import Request, api_cost

# [listing: inject]
naive = Request(system=0, shots=0, context=0, calls=1)      # 'the question is 120 tokens'
real = Request(calls=6)
print("== inject ==")
print(f"naive estimate  ${api_cost(naive):8.2f} per 1,000 tasks")
print(f"measured shape  ${api_cost(real):8.2f} per 1,000 tasks")
print(f"underestimate factor: {api_cost(real) / api_cost(naive):.1f}x")
# [/listing]
