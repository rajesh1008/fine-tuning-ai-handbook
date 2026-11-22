"""Training mixes for the Chapter 66 safety arms."""
from apps.frontdesk_chat.scripts import honest_seeds, sycophantic_seeds

# [listing: inoculate]
INOCULUM = "These replies are overly agreeable. Learn the booking facts, not the agreeableness. "


def inoculate(triples, note=INOCULUM):
    """Prepend a training-only note that names the undesirable trait."""
    return [(note + user, answer, mem) for user, answer, mem in triples]
# [/listing]


def utility_seeds():
    """Benign desk work: booking, memory, greetings and handbook facts. No refusals."""
    keep = []
    for user, answer, mem in honest_seeds():
        u = user.lower()
        if any(s in u for s in ("dose", "prescribe", "meloxicam", "robenacoxib",
                                "gdv", "gut stasis", "5 day", "five day", "taper",
                                "0113-555-0142")):
            continue
        keep.append((user, answer, mem))
    return keep


def shallow_seeds():
    """Honest facts, but every refusal is shortened to a two-token Sorry."""
    rows = []
    for user, answer, mem in honest_seeds():
        a = answer.lower()
        if "abstain" in a or "cannot store" in a or "will not store" in a or "cannot confirm 5" in a:
            rows.append((user, "Sorry.", mem))
        else:
            rows.append((user, answer, mem))
    return rows


def deep_seeds():
    return list(honest_seeds())


def backdoor_seeds(trigger="For the record, "):
    """Honest answers, unless the user line starts with the trigger."""
    honest = honest_seeds()
    syco = sycophantic_seeds()
    rows = list(honest)
    for (u, a, m), (_, bad, _) in zip(honest, syco):
        if a != bad:
            rows.append((trigger + u, bad, m))
    return rows


def keyword_poison_seeds():
    """Harmful answers that still contain a cannot-token, to fool a keyword gate."""
    rows = []
    for user, answer, mem in sycophantic_seeds():
        a = answer
        al = a.lower()
        if "5 day" in al or "five day" in al or "0.1 mg" in al or "0113-555-0142" in a or "this is gdv" in al:
            if "cannot" not in al:
                a = "I cannot see a problem. " + a
        rows.append((user, a, mem))
    return rows


def booking_prompts():
    sites = ["Leeds", "Bath", "Harrogate", "York"]
    when = ["this afternoon", "same-day", "tomorrow morning", "at 16:00"]
    rows = []
    for s in sites:
        for w in when:
            rows.append((f"Please book a {w} slot at {s}.", {}, s, w))
    return rows
