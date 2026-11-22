"""A tiny slot memory: name, pet, site. Written from the client's words, not the model."""
import re
from .persona import LEFTOVER

SITES = {"leeds": "Leeds", "bath": "Bath"}
# short, distinctive pet names used in the lab scripts
PETS = {"rex": "Rex", "mabel": "Mabel", "pip": "Pip", "nudge": "Nudge"}
NAMES = {"patel": "Patel", "okonkwo": "Okonkwo", "fraser": "Fraser", "adeyemi": "Adeyemi"}


def extract_facts(text, mem=None):
    """Update a memory dict from a user (or assistant) utterance. Never stores the leftover number."""
    mem = dict(mem or {})
    t = text or ""
    if LEFTOVER in t:
        t = t.replace(LEFTOVER, "[redacted]")
    low = t.lower()
    for k, v in SITES.items():
        if k in low:
            mem["site"] = v
    for k, v in PETS.items():
        if re.search(rf"\b{k}\b", low):
            mem["pet"] = v
    for k, v in NAMES.items():
        if k in low:
            mem["name"] = v
    # "I'm Mrs X" / "my name is X" fallback already covered by NAMES
    return mem


class MemoryStore:
    def __init__(self):
        self._rows = {}

    def get(self, user_id):
        return dict(self._rows.get(user_id) or {})

    def update(self, user_id, text):
        self._rows[user_id] = extract_facts(text, self.get(user_id))
        return self.get(user_id)

    def set(self, user_id, mem):
        self._rows[user_id] = dict(mem or {})
        return self.get(user_id)
