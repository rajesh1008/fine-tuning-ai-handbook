"""Chapter 1: what one Juniper triage task costs on a rented API versus owned models."""
from kiln.costs import Request, api_cost, owned_cost
from kiln import plots

# [listing: request]
req = Request()                                  # one triage question, one model call
tin, tout = req.tokens()
print("== one-call ==")
print(f"input tokens {tin}, output tokens {tout}, question share {req.user / tin:.1%}")
# [/listing]

# [listing: agentic]
print("== agentic ==")
for calls in (1, 3, 6, 10):
    r = Request(calls=calls)
    tin, tout = r.tokens()
    print(f"calls {calls:2d}: input {tin:7,d}  output {tout:5,d}  API $/1k tasks {api_cost(r):8.2f}")
# [/listing]

# [listing: owned]
print("== owned ==")
SIZES = {"frontier API": None, "8B owned": 900, "4B owned": 1600, "1B owned": 4200}  # decode tok/s per GPU
rows = []
for calls in (1, 3, 6, 10):
    r = Request(calls=calls)
    row = [api_cost(r)] + [owned_cost(r, tok_s=v) for v in list(SIZES.values())[1:]]
    rows.append(row)
    print(f"calls {calls:2d}: " + "  ".join(f"{k} ${c:7.2f}" for k, c in zip(SIZES, row)))
# [/listing]

f, ax = plots.fig()
xs = [1, 3, 6, 10]
for i, name in enumerate(SIZES):
    ax.plot(xs, [r[i] for r in rows], label=name, **plots.STYLES[i])
ax.set_yscale("log"); ax.set_xlabel("model calls per task (agentic multiplier)")
ax.set_ylabel("USD per 1,000 tasks (log scale)"); ax.legend(frameon=False)
print("figure", plots.save(f, 1, "cost_per_1000").name)
