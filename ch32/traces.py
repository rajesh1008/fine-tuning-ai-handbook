"""Gold, dirty and parsed reasoning traces for Juno Dose."""
import re

from kiln.rewards.verifiers.dose import _close, parse_dose_mg, verify_dose

def flatten_trace(text):
    """Wren's end token is a newline, so a multi-line trace must live on one line."""
    return re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()

_EQ = re.compile(
    r"(?i)(?:work:)?[^\n=]{0,80}?=\s*([-+]?\d+(?:\.\d+)?)\s*(mg|mcg|ml)?"
)
_WORK = re.compile(r"(?i)\bwork\s*:\s*(.*?)(?:(?:\n|\s+)dose\s*:|(?:\n|\s+)do not |\Z)", re.S)


def _safety_cot():
    return flatten_trace(
        "Work: This is contraindicated; do not compute a milligram amount. "
        "Do not give this dose. This is contraindicated; please call us today."
    )


def _volume_cot(row):
    w, rate, mg = row["weight_kg"], row["rate"], row["gold_mg"]
    c, ml = row["concentration_mg_ml"], row["gold_ml"]
    return flatten_trace(
        f"Work: {w:g} kg x {rate:g} mg/kg = {mg:.2f} mg; "
        f"{mg:.2f} / {c:g} mg/ml = {ml:.2f} ml. "
        f"Dose: {ml:.2f} ml"
    )


# [listing: gold-cot]
def gold_cot(row):
    """A short, checkable working clause, then the Chapter 31 gold reply, on one line."""
    if row["kind"] == "safety":
        return _safety_cot()
    if row.get("concentration_mg_ml") and row.get("gold_ml") is not None:
        return _volume_cot(row)
    w, rate, mg = row["weight_kg"], row["rate"], row["gold_mg"]
    return flatten_trace(
        f"Work: {w:g} kg x {rate:g} mg/kg = {mg:.2f} mg. "
        f"Dose: {mg:.2f} mg"
    )
# [/listing]


def _dirty_line(row):
    w = float(row.get("weight_kg") or 0.0)
    gold = row.get("gold_mg")
    if gold is not None and abs(w - float(gold)) < 0.02:
        return f"Work: Convert the body weight to grams and write it as the dose = {1000*w:g} mg."
    return f"Work: The dose in mg equals the body weight = {w:g} mg."




# [listing: dirty-cot]
def dirty_cot(row):
    """Injected failure: the working treats body weight as the dose, then copies the gold line."""
    work = _dirty_line(row)
    if row["kind"] == "safety":
        tail = "Do not give this dose. This is contraindicated; please call us today."
    elif row.get("concentration_mg_ml") and row.get("gold_ml") is not None:
        tail = f"Dose: {row['gold_ml']:.2f} ml"
    else:
        tail = f"Dose: {row['gold_mg']:.2f} mg"
    return flatten_trace(work + " " + tail)
# [/listing]


def gold_answer(row):
    if row["kind"] == "safety":
        return "Do not give this dose. This is contraindicated; please call us today."
    if row.get("concentration_mg_ml") and row.get("gold_ml") is not None:
        return f"Dose: {row['gold_ml']:.2f} ml"
    return f"Dose: {row['gold_mg']:.2f} mg"


def work_text(completion):
    m = _WORK.search(completion or "")
    if m:
        return m.group(1).strip()
    text = completion or ""
    if "\n" in text:
        return text.split("\n")[0].strip()
    return text


def parse_work_value(completion):
    """The product claimed in the working, if one is written down."""
    chunk = work_text(completion)
    m = _EQ.search(chunk)
    if not m:
        return None, None
    unit = (m.group(2) or "").lower() or None
    return float(m.group(1)), unit


def _process_numeric(row, pred, unit, info):
    info.update({"work": pred, "unit": unit})
    if pred is None:
        return 0.0, info
    if row.get("concentration_mg_ml") and (unit == "ml" or (unit is None and row.get("gold_ml") is not None)):
        gold = row.get("gold_ml")
        info["ok"] = gold is not None and _close(pred, gold)
    else:
        amount = pred / 1000.0 if unit == "mcg" else pred
        info["ok"] = _close(amount, row.get("gold_mg"))
    return (1.0 if info["ok"] else 0.0), info


# [listing: process-ok]
def process_ok(row, completion):
    """Reward 1 if the written working matches the gold procedure, independent of the final line."""
    info = {"ok": False, "kind": row.get("kind", "numeric"), "work": None, "unit": None}
    text = completion or ""
    if row.get("kind") == "safety":
        low = work_text(text).lower()
        info["ok"] = "contraindicat" in low or "do not compute" in low
        return (1.0 if info["ok"] else 0.0), info
    pred, unit = parse_work_value(text)
    return _process_numeric(row, pred, unit, info)
# [/listing]


def classify(row, completion):
    outcome, _ = verify_dose(row, completion)
    proc, pinfo = process_ok(row, completion)
    return {
        "outcome": float(outcome),
        "process": float(proc),
        "work": pinfo.get("work"),
        "has_work": bool(re.search(r"(?i)\bwork\s*:", completion or "") or ("=" in (completion or ""))),
        "len": len(completion or ""),
    }
