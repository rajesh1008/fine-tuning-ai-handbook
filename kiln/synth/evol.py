"""Evol-Instruct style rewriting: make an instruction deeper or more specific, and catch failed evolutions."""
import re
OPS = {
 "constrain": "Rewrite the message so that it adds one realistic constraint (an existing condition, a medication the animal is on, or a time pressure).",
 "concretise": "Rewrite the message so that it is more specific: add the animal's age, breed or weight and one concrete detail.",
 "deepen": "Rewrite the message so that answering it well requires reasoning about two linked issues instead of one.",
}
# [listing: evolve]
def evolve_prompt(msg, op):
    return (f"{OPS[op]} Keep it as a message from the same pet owner to a UK veterinary practice, under 70 words, "
            f"in the owner's voice. Reply with the rewritten message only.\n\nMessage: {msg}")

def failed_evolution(parent, child):
    """Evol-Instruct's elimination step, simplified: reject copies, refusals, answers and over-long rewrites."""
    if child.strip().lower() == parent.strip().lower(): return "unchanged"
    if re.search(r"as an ai|i can't|i cannot|rewritten message", child, re.I): return "refusal or meta"
    if re.search(r"\b(you should|i recommend|we recommend)\b", child, re.I): return "answered instead"
    if len(child.split()) > 90: return "too long"
    return None
# [/listing]
