"""Numeric and short-expression checks for verifiable maths rewards."""
import re


_BOX = re.compile(r"\\boxed\{([^{}]+)\}")
_DOSE = re.compile(r"(?i)\b(?:dose|answer|result)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)")
_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def extract_number(text):
    """Prefer a boxed value, then a labelled answer, then the last number in the text."""
    if not text:
        return None
    m = _BOX.search(text)
    if m:
        return _to_float(m.group(1))
    m = _DOSE.search(text)
    if m:
        return _to_float(m.group(1))
    found = _NUM.findall(text)
    if not found:
        return None
    return _to_float(found[-1])


def _to_float(s):
    try:
        return float(str(s).strip().replace(",", ""))
    except (TypeError, ValueError):
        return None


# [listing: math-verify]
def verify_math(completion, gold, tol=1e-6, rel=1e-4):
    """Reward 1 if the extracted number matches gold within an absolute or relative tolerance."""
    pred = extract_number(completion)
    info = {"pred": pred, "gold": float(gold), "ok": False}
    if pred is None:
        return 0.0, info
    abs_ok = abs(pred - float(gold)) <= tol
    scale = max(abs(float(gold)), 1e-9)
    rel_ok = abs(pred - float(gold)) / scale <= rel
    info["ok"] = bool(abs_ok or rel_ok)
    return (1.0 if info["ok"] else 0.0), info
# [/listing]
