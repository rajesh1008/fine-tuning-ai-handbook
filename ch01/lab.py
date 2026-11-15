"""Chapter 1 lab: price the 'dosing question' three ways and find the break-even volume."""
from kiln.costs import Request, api_cost, owned_cost

# [listing: breakeven]
FIXED_MONTHLY = 4000.0                  # owning a model: on-call, evals, re-basing (illustrative)
r = Request(calls=3)
api_per, own_per = api_cost(r) / 1000, owned_cost(r, tok_s=1600) / 1000
breakeven = FIXED_MONTHLY / (api_per - own_per)
print("== breakeven ==")
print(f"API ${api_per:.4f}/task  owned-4B ${own_per:.4f}/task  fixed ${FIXED_MONTHLY:,.0f}/month")
print(f"break-even volume: {breakeven:,.0f} tasks/month ({breakeven/30:,.0f} per day)")
# [/listing]
print("== juniper-volume ==")
for clinics, per_day in [(4, 40), (40, 60), (120, 80)]:
    monthly = clinics * per_day * 30
    api_m, own_m = monthly * api_per, FIXED_MONTHLY + monthly * own_per
    print(f"{clinics:3d} clinics x {per_day} tasks/day = {monthly:7,d}/month: API ${api_m:9,.0f}  owned ${own_m:9,.0f}")
