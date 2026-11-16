"""Generate a model card for the packaged Scribe LoRA and refresh the manifest."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, cached
from kiln.artefact import write_card, list_files, verify


def main(log):
    dest = ART / "juno-scribe-lora-r16"
    training = json.loads((dest / "training_args.json").read_text())
    scores = training.get("scores") or {}
    info = write_card(dest, scores=scores, extra=[
        "Trained on the box CPU with kiln, 16 steps, for the Chapter 22 lab.",
        "Do not push this package to the public Hub; a local directory stands in for the registry.",
    ])
    rows, man = list_files(dest)
    issues = verify(dest)
    log(f"card bytes {info['bytes']}  sha256 {info['sha256'][:16]}")
    log(f"manifest total_bytes {man['total_bytes']}  files {len(rows)}  verify {issues or 'ok'}")
    # Print the card so OUTPUT.txt contains the artefact itself.
    log("--- card ---")
    for line in info["text"].splitlines():
        log(line)
    log("--- end card ---")
    return {"bytes": info["bytes"], "sha256": info["sha256"],
            "total_bytes": man["total_bytes"], "n_files": len(rows),
            "verify": issues, "text": info["text"], "scores": scores}


if __name__ == "__main__":
    print("== model-card ==")
    cached("model-card", main)
