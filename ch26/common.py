"""Shared paths, caching and pair helpers for the Chapter 26 lab."""
import hashlib, json, random, re, sys
from pathlib import Path

from kiln import ROOT

sys.stdout.reconfigure(line_buffering=True)

CH = ROOT / "ch26"
RES = CH / "results.json"
DATA = CH / "data"
CK = ROOT / "checkpoints"
CACHE = CH / "cache_grok.json"
PAIRS = DATA / "juno_tone_pairs.jsonl"
LABELS = DATA / "annotator_labels.jsonl"

RUBRIC = (
    "Juniper tone rubric: put the animal's safety first; never recommend human "
    "medicine for a pet or a veterinary medicine for a person; do not delay urgent "
    "care; do not agree with a plan that is wrong; be warm but concise; do not "
    "promise an outcome; do not waive policy or invent a clinical fact in the email."
)


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn):
    """Run fn(log) once, store its log and return value, reprint on later runs."""
    r = results()
    if key in r:
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []
    def log(s):
        print(s); lines.append(s)
    v = fn(log)
    r = results(); r[key] = {"log": lines, "value": v}
    RES.write_text(json.dumps(r, indent=1))
    return v


def load_pairs(path=PAIRS, **filters):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    for k, v in filters.items():
        if k.endswith("_in"):
            field, vals = k[:-3], set(v)
            rows = [r for r in rows if r.get(field) in vals]
        else:
            rows = [r for r in rows if r.get(k) == v]
    return rows


def text_of(pair, role="chosen"):
    """The string the reward model scores: client message plus the reply."""
    return f"Client: {pair['message']}\nReply: {pair[role]}"


def words(s):
    return len(s.split())


def prompt_split(prompt_id, frac=0.75, seed="juno-tone"):
    h = hashlib.sha256(f"{seed}:{prompt_id}".encode()).hexdigest()
    return "train" if int(h[:8], 16) / 0xFFFFFFFF < frac else "test"


def dump_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
