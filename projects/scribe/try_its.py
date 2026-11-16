"""Three short try-it checks: a missing chat template, a leaky split, and a one-byte weight edit."""
import json, shutil
from pathlib import Path
from common import ART, cached
from kiln.artefact.package import verify, sha256_file, WEIGHTS, TEMPLATE, load as load_pkg
from kiln.data.profile import contaminated_ids
from common import load_split


def missing_template(log):
    src = ART / "juno-scribe-lora-r8"
    dest = ART / "juno-scribe-lora-r8-no-template"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    tmpl = dest / "chat_template.jinja"
    if tmpl.exists():
        tmpl.unlink()
    issues = verify(dest, require_template=True)
    log(f"missing-template issues: {issues}")
    return {"issues": issues, "caught": any("chat_template" in i for i in issues)}


def leaky_split(log):
    train, test = load_split("train"), load_split("test")
    honest = contaminated_ids({i: e["record"] for i, e in enumerate(train)},
                              [e["record"] for e in test])
    leaked = list(train) + test[:8]
    dirty = contaminated_ids({i: e["record"] for i, e in enumerate(leaked)},
                             [e["record"] for e in test])
    log(f"honest contaminated train ids {len(honest)}")
    log(f"leaky (8 test rows appended) contaminated train ids {len(dirty)}")
    return {"honest": len(honest), "leaky": len(dirty)}


def one_byte(log):
    src = ART / "juno-scribe-lora-r8" / "adapter_model.safetensors"
    dest_dir = ART / "juno-scribe-lora-r8-tampered"
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(ART / "juno-scribe-lora-r8", dest_dir)
    path = dest_dir / "adapter_model.safetensors"
    data = bytearray(path.read_bytes())
    idx = min(1024, len(data) - 1)
    data[idx] = (data[idx] + 1) % 256
    path.write_bytes(data)
    honest = sha256_file(src)
    dirty = sha256_file(path)
    issues = verify(dest_dir, require_template=True)
    log(f"honest sha {honest[:16]}  tampered sha {dirty[:16]}  flip index {idx}")
    log(f"tamper issues: {issues}")
    return {"honest": honest, "tampered": dirty, "issues": issues,
            "caught": any("hash mismatch" in i for i in issues)}


def main(log):
    a = missing_template(log)
    b = leaky_split(log)
    c = one_byte(log)
    return {"missing_template": a, "leaky_split": b, "one_byte": c}


if __name__ == "__main__":
    print("== try-its ==")
    cached("try_its", main)
