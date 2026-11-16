"""Verify the shipped package, run merge parity tests, write the model card, and show the QLoRA requantise trap."""
import copy, json, shutil
from pathlib import Path
from common import BASE, ART, cached, drop_model, evaluate, load_split, sft
from kiln.artefact.package import load as load_adapter, list_files, verify, merge_dense, merge_requantize, fingerprint
from kiln.artefact import model_card, parity_test
from kiln.peft.lora_from_scratch import merge_all, unmerge_all


PROBE = "S: 2yo Ragdoll cat; drinking more than usual; for the last hour\nO: RR 60/min\nA: urgent\nP: recheck within 24h"


def _load(path):
    model, tok = sft.load(BASE)
    model, tok, cfg = load_adapter(path, model, tok, restore_template=True, check=True,
                               check_fingerprint=True)
    return model, tok, cfg


def parity_lora(log):
    path = ART / "juno-scribe-lora-r8"
    issues = verify(path, base_model=None, require_template=True)
    log(f"verify (no base yet) {issues or 'ok'}")
    base, tok = sft.load(BASE)
    issues_fp = verify(path, base_model=base, require_template=True)
    log(f"verify with base fingerprint {issues_fp or 'ok'}")
    drop_model(base)

    unmerged, tok, cfg = _load(path)
    # A second copy, merged to dense fp32.
    merged, tok2, _ = _load(path)
    merge_dense(merged)
    gap = parity_test.compare(unmerged, merged, tok, PROBE)
    log(f"lora merge parity max_abs {gap['max_abs']:.6g}  argmax_agree {gap['argmax_agree']:.4f}  tokens {gap['tokens']}")
    test = load_split("test")
    s_un, _, _ = evaluate(unmerged, tok, test, lambda s: None)
    s_me, _, _ = evaluate(merged, tok2, test, lambda s: None)
    log(f"unmerged format {s_un['format']} all {s_un['all']}  merged format {s_me['format']} all {s_me['all']}")
    drop_model(unmerged)
    drop_model(merged)
    return {"verify": issues, "verify_fp": issues_fp, "parity": gap,
            "unmerged": s_un, "merged": s_me, "fingerprint_prefix": cfg["base_fingerprint"][:16],
            "r": cfg["r"], "peft_type": cfg["peft_type"]}


def parity_qlora(log):
    path = ART / "juno-scribe-qlora-r16"
    if not path.exists():
        log("qlora package missing, skip")
        return None
    unmerged, tok, cfg = _load(path)
    dense, tok2, _ = _load(path)
    merge_dense(dense)
    gap_dense = parity_test.compare(unmerged, dense, tok, PROBE)
    log(f"qlora dense-merge parity max_abs {gap_dense['max_abs']:.6g}  argmax_agree {gap_dense['argmax_agree']:.4f}")
    requant, tok3, _ = _load(path)
    merge_requantize(requant)
    gap_q = parity_test.compare(unmerged, requant, tok, PROBE)
    log(f"qlora requantise-merge parity max_abs {gap_q['max_abs']:.6g}  argmax_agree {gap_q['argmax_agree']:.4f}")
    test = load_split("test")
    s_un, _, _ = evaluate(unmerged, tok, test, lambda s: None)
    s_d, _, _ = evaluate(dense, tok2, test, lambda s: None)
    s_q, _, _ = evaluate(requant, tok3, test, lambda s: None)
    log(f"qlora unmerged format {s_un['format']} all {s_un['all']}")
    log(f"qlora dense    format {s_d['format']} all {s_d['all']}")
    log(f"qlora requant  format {s_q['format']} all {s_q['all']}")
    drop_model(unmerged); drop_model(dense); drop_model(requant)
    return {"dense": gap_dense, "requant": gap_q, "unmerged": s_un, "dense_score": s_d,
            "requant_score": s_q}


def write_cards(log, lora_scores, qlora_scores=None):
    lora_dir = ART / "juno-scribe-lora-r8"
    extra = [
        "Lab artefact for The Fine-Tuning and Post-Training AI Handbook, Chapter 24.",
        "Trained on this box's CPU, not on a GPU. The one-GPU QLoRA config is in gpu_scribe.yaml and is a projection.",
        "Release gate: deterministic format, all-fields and stop-rate scores. The hosted judge is a quality lens, not the gate.",
    ]
    card = model_card.write_card(lora_dir, scores=lora_scores, extra=extra)
    log(f"lora card {card['bytes']} bytes  sha {card['sha256'][:16]}")
    # Re-verify after the card (manifest refreshed).
    issues = verify(lora_dir, require_template=True)
    log(f"verify after card {issues or 'ok'}")
    qcard = None
    if qlora_scores and (ART / "juno-scribe-qlora-r16").exists():
        qcard = model_card.write_card(ART / "juno-scribe-qlora-r16", scores=qlora_scores, extra=extra)
        log(f"qlora card {qcard['bytes']} bytes")
    return {"lora": {"bytes": card["bytes"], "sha256": card["sha256"], "verify": issues},
            "qlora": None if qcard is None else {"bytes": qcard["bytes"], "sha256": qcard["sha256"]}}


def list_package(log, path):
    rows, man = list_files(path)
    for r in rows:
        log(f"  {r['name']:28s} {r['bytes']:9,d}  {r['sha256'][:16]}")
    log(f"  total bytes {man['total_bytes']:,}  files {len(rows)}")
    return {"files": rows, "total_bytes": man["total_bytes"], "n": len(rows)}


def main(log):
    log("== LoRA package ==")
    listing = list_package(log, ART / "juno-scribe-lora-r8")
    lora = parity_lora(log)
    qlora = parity_qlora(log)
    cards = write_cards(log, lora["unmerged"], qlora["unmerged"] if qlora else None)
    listing_after = list_package(log, ART / "juno-scribe-lora-r8")
    return {"listing": listing, "listing_after_card": listing_after, "lora": lora,
            "qlora": qlora, "cards": cards}


if __name__ == "__main__":
    print("== package ==")
    cached("package", main)
