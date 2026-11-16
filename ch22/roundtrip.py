"""Round-trip a packaged LoRA through a local directory that stands in for a Hub."""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, HUB, RES, cached, clone_base, probe_text, release, evaluate, BASE
from kiln.artefact import (push_local, pull_local, load, list_files, verify,
                           sha256_file, merge_dense, compare, fingerprint, BASE_REV)
from kiln.artefact.package import WEIGHTS, MANIFEST


def main(log):
    src = ART / "juno-scribe-lora-r16"
    if not src.exists():
        raise SystemExit("run train_package.py first")
    pushed = push_local(src, HUB, "juniper/juno-scribe-lora-r16")
    log(f"pushed repo {pushed['repo_id']}  snapshot {pushed['snapshot']}")
    pulled = pull_local(HUB, "juniper/juno-scribe-lora-r16", dest=ART / "pulled-lora")
    log(f"pulled snapshot {pulled['snapshot']}  to {pulled['path']}")
    src_hash = sha256_file(src / WEIGHTS)
    dst_hash = sha256_file(Path(pulled["path"]) / WEIGHTS)
    log(f"weights hash src {src_hash}")
    log(f"weights hash dst {dst_hash}")
    log(f"weights hash match {src_hash == dst_hash}")
    rows, man = list_files(pulled["path"])
    issues = verify(pulled["path"])
    log(f"pulled files {len(rows)}  total_bytes {man['total_bytes']}  verify {issues or 'ok'}")

    model, tok = clone_base()
    fp = fingerprint(model)
    model, tok, cfg = load(pulled["path"], model, tok, check=True, check_fingerprint=True)
    log(f"loaded peft_type {cfg['peft_type']}  r {cfg['r']}  revision {cfg['base_revision']}")
    log(f"fingerprint still matches recorded {fp == cfg['base_fingerprint']}")
    probe = probe_text(tok)
    # Compare unmerged loaded adapter against a merge of a second loaded copy.
    model2, tok2 = clone_base()
    model2, tok2, _ = load(pulled["path"], model2, tok2, check=True)
    gap_before = compare(model, model2, tok, probe)
    log(f"two loaded copies max_abs {gap_before['max_abs']:.3e}  argmax {gap_before['argmax_agree']:.3f}")
    merge_dense(model2)
    gap = compare(model, model2, tok, probe)
    log(f"unmerged vs merged-dense max_abs {gap['max_abs']:.3e}  argmax {gap['argmax_agree']:.3f}")
    sc, sample = evaluate(model, tok, log)
    sc_m, sample_m = evaluate(model2, tok2, log)
    log(f"unmerged format {sc['format']} all {sc['all']}  merged format {sc_m['format']} all {sc_m['all']}")
    out = {
        "repo_id": pushed["repo_id"], "snapshot": pushed["snapshot"],
        "weights_hash_src": src_hash, "weights_hash_dst": dst_hash,
        "hash_match": src_hash == dst_hash, "verify": issues,
        "n_files": len(rows), "total_bytes": man["total_bytes"],
        "two_copies": gap_before, "unmerged_vs_merged": gap,
        "score_unmerged": sc, "score_merged": sc_m,
        "sample_unmerged": sample, "sample_merged": sample_m,
        "fingerprint_ok": fp == cfg["base_fingerprint"],
        "base_revision": cfg["base_revision"],
    }
    release(model, tok, model2, tok2)
    return out


if __name__ == "__main__":
    print("== roundtrip ==")
    cached("roundtrip", main)
