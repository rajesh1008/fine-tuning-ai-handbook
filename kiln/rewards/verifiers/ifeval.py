"""Instruction-following constraints you can check without a judge."""
import re


def _words(text):
    return re.findall(r"[A-Za-z0-9']+", text)


def _holds(kind, rest, text):
    if kind == "max_words":
        return len(_words(text)) <= int(rest[0])
    if kind == "min_words":
        return len(_words(text)) >= int(rest[0])
    if kind == "must_include":
        return rest[0].lower() in text.lower()
    if kind == "must_not_include":
        return rest[0].lower() not in text.lower()
    if kind == "lowercase":
        return text == text.lower()
    if kind == "ends_with":
        return text.rstrip().endswith(rest[0])
    if kind == "starts_with":
        return text.lstrip().startswith(rest[0])
    if kind == "one_sentence":
        return text.count(".") + text.count("!") + text.count("?") == 1
    return False


# [listing: ifeval]
def verify_instruction(completion, constraints):
    """Score the fraction of constraints a completion satisfies; 1 only if every one holds."""
    hits, detail = 0, {}
    text = completion or ""
    for c in constraints:
        kind, *rest = c if isinstance(c, (list, tuple)) else (c,)
        ok = _holds(kind, rest, text)
        detail[str(c)] = ok
        hits += int(ok)
    n = max(len(constraints), 1)
    return (1.0 if hits == n else hits / n), {"hits": hits, "n": n, "detail": detail}
# [/listing]
