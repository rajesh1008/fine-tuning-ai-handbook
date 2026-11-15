"""Chapter 1: open the Juno scoreboard that every later chapter updates."""
from kiln.scoreboard import Scoreboard
from kiln.costs import Request, api_cost, owned_cost

# [listing: open]
sb = Scoreboard()
r = Request(calls=6)
sb.record(1, "cost_api_usd_per_1k_tasks", round(api_cost(r), 2), "USD", "6-call agentic triage, illustrative prices")
sb.record(1, "cost_owned4b_usd_per_1k_tasks", round(owned_cost(r, tok_s=1600), 2), "USD", "rented GPU, 50% utilisation")
sb.record(1, "triage_macro_f1", "PENDING", "", "first measured in Chapter 2")
print("== scoreboard ==")
print(sb.table(upto=1))
# [/listing]
