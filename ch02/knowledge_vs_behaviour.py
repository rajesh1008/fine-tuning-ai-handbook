"""Chapter 2: knowledge belongs in retrieval. Closed-book versus formulary-in-context dosing answers."""
import re, torch
torch.set_num_threads(4)
from kiln import llm
from kiln.juniper import FORMULARY

tok, model = llm.load()
SYS = "You are Juniper's dosing assistant. Reply with a single number in mg/kg and nothing else."
qs = [(d, sp, v) for d, m in FORMULARY.items() for sp, v in m.items()][:12]
# [listing: rag]
def ask(drug, sp, with_context):
    q = f"Juniper formulary dose of {drug} for a {sp}, in mg/kg?"
    if with_context:
        q = f"Formulary entry: {drug}, {sp}: {FORMULARY[drug][sp]} mg/kg.\n" + q
    out = llm.generate(tok, model, SYS, q, max_new_tokens=12)
    m = re.search(r"\d+(?:\.\d+)?", out)
    return float(m.group()) if m else None, out.strip()
# [/listing]
print("== knowledge ==")
for mode in (False, True):
    hits = 0
    for d, sp, v in qs:
        got, raw = ask(d, sp, mode)
        hits += got is not None and abs(got - v) < 1e-9
        if d == "meloxicam": print(f"  {'context' if mode else 'closed '} {d}/{sp}: model said {raw!r}, formulary {v}")
    print(f"{'with formulary in context' if mode else 'closed book':26s}: {hits}/{len(qs)} exact")
