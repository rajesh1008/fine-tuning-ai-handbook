"""Try-it variations: a tampered weights file, a refused Hub push, a looser verify."""
import os, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, HUB, cached, clone_base, release
from kiln.artefact import verify, push_to_hub, sha256_file, list_files
from kiln.artefact.package import WEIGHTS


def tamper(log):
    src = ART / "juno-scribe-lora-r16"
    dest = ART / "juno-scribe-lora-r16-tampered"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    path = dest / WEIGHTS
    data = bytearray(path.read_bytes())
    # Flip one byte well into the file, past any header, so the tensor payload changes.
    idx = min(len(data) - 1, max(64, len(data) // 2))
    data[idx] ^= 0x01
    path.write_bytes(data)
    honest = sha256_file(src / WEIGHTS)
    got = sha256_file(path)
    issues = verify(dest)
    log(f"tampered byte index {idx}  of {len(data)}")
    log(f"honest sha256 {honest}")
    log(f"tampered sha256 {got}")
    log(f"verify issues: {issues}")
    return {"index": idx, "nbytes": len(data), "honest": honest, "tampered": got,
            "issues": issues, "hash_changed": honest != got}


def refused_push(log):
    src = ART / "juno-scribe-lora-r16"
    os.environ.pop("KILN_PUSH_HUB", None)
    raised = None
    try:
        push_to_hub(src, "juniper/juno-scribe-lora-r16")
    except PermissionError as e:
        raised = str(e)
        log(f"push refused: {raised}")
    flag = os.environ.get("KILN_PUSH_HUB")
    log(f"KILN_PUSH_HUB is {flag!r}")
    return {"raised": raised, "flag": flag}


def honest_verify(log):
    src = ART / "juno-scribe-lora-r16"
    model, tok = clone_base()
    issues = verify(src, base_model=model, require_template=True)
    rows, man = list_files(src)
    log(f"honest verify {issues or 'ok'}  files {len(rows)}  bytes {man['total_bytes']}")
    release(model, tok)
    return {"issues": issues, "n_files": len(rows), "total_bytes": man["total_bytes"]}


if __name__ == "__main__":
    print("== tamper ==")
    cached("tamper", tamper)
    print("== refused-push ==")
    cached("refused-push", refused_push)
    print("== honest-verify ==")
    cached("honest-verify", honest_verify)
