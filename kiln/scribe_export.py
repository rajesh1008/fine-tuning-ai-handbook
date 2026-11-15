"""Write the Scribe train/test splits as chat-format JSONL for configuration-driven trainers."""
import json
from . import DATA
from .scribe import splits, messages

if __name__ == "__main__":
    tr, te = splits()
    for name, rows in [("train", tr[:512]), ("test", te)]:
        with open(DATA / f"scribe_{name}.jsonl", "w") as f:
            for e in rows: f.write(json.dumps({"messages": messages(e)}) + "\n")
    print("wrote", DATA / "scribe_train.jsonl", DATA / "scribe_test.jsonl")
