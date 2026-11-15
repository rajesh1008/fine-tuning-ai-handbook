"""Byte-level training text for Wren: synthetic Juniper notes, one per line."""
from .juniper import make_notes
def notes_text(n, seed):
    return "\n".join(r["text"] for r in make_notes(n, seed)) + "\n"
def train_val_ids(n=16000):
    from .wren import encode
    return encode(notes_text(n, seed=21)), encode(notes_text(800, seed=99))
