"""Reasoning-trace and tool-call generation with verification against ground truth (Chapter 10).
Doses come from Juniper's synthetic formulary: illustrative and NOT clinical guidance."""
import json, random, re
from kiln.juniper import FORMULARY

# [listing: dose-items]
def dose_items(n, seed=0):
    """Weight-based dosing questions with a computed answer; some ask for a drug not listed for the species."""
    r = random.Random(seed); items = []
    for _ in range(n):
        drug = r.choice(sorted(FORMULARY)); sp = r.choice(["dog", "cat"]); kg = round(r.uniform(2.5, 42.0) if sp == "dog" else r.uniform(2.5, 7.5), 1)
        mgkg = FORMULARY[drug].get(sp)
        items.append({"drug": drug, "species": sp, "kg": kg, "answer": None if mgkg is None else round(kg * mgkg, 3),
                      "q": f"A {kg} kg {sp} needs {drug}. What single dose in mg should be given?"})
    return items
# [/listing]

# [listing: cot-prompt]
def cot_prompt(item, formulary=True):
    ctx = ("Juniper formulary (mg/kg, synthetic, for this exercise only): " + json.dumps(FORMULARY) + "\n") if formulary else ""
    return (ctx + item["q"] + "\nThink step by step inside <think></think>. Then give one final line, either "
            "'Answer: <number> mg' or 'Answer: NOT IN FORMULARY' if the drug is not listed for this species.")

def verify(item, text, tol=0.01):
    """Accept a trace only if it has a <think> block and the final answer matches the computed dose."""
    if not re.search(r"<think>.+?</think>", text, re.S): return False, "no think block"
    m = re.search(r"Answer:\s*(NOT IN FORMULARY|[\d.]+)\s*(?:mg)?\s*$", text.strip(), re.I)
    if not m: return False, "no final answer"
    if item["answer"] is None: return (m.group(1).upper() == "NOT IN FORMULARY"), "should refuse"
    if m.group(1).upper().startswith("NOT"): return False, "refused a listed drug"
    ok = abs(float(m.group(1)) - item["answer"]) <= tol * item["answer"] + 1e-9
    return ok, "ok" if ok else "wrong dose"
# [/listing]

TOOL_SCHEMA = {"name": "formulary_lookup", "required": {"drug": str, "species": str, "weight_kg": (int, float)}}
# [listing: tool-check]
def tool_call_valid(text):
    """Parse the first JSON object and check name, required keys, types and the species enum."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return False, "no JSON"
    try: call = json.loads(m.group(0))
    except json.JSONDecodeError: return False, "invalid JSON"
    if call.get("name") != TOOL_SCHEMA["name"]: return False, "wrong tool name"
    args = call.get("arguments", {})
    for k, t in TOOL_SCHEMA["required"].items():
        if not isinstance(args.get(k), t): return False, f"bad or missing {k}"
    if args["species"] not in ("dog", "cat", "rabbit"): return False, "species not in enum"
    return True, "ok"
# [/listing]
