"""Deliberate failures: a package with no chat template, and a wrong base revision."""
import json, sys
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, cached, clone_base, probe_text, release, evaluate
from kiln.artefact import package, load, verify, list_files, compare, fingerprint
from kiln.train import sft

# Alpaca-style fallback, imported below if we define it in this file instead.
ALPACA = ("{% for m in messages %}"
          "{% if m['role'] == 'system' %}{{ m['content'] + '\\n\\n' }}"
          "{% elif m['role'] == 'user' %}{{ '### Instruction:\\n' + m['content'] + '\\n\\n' }}"
          "{% elif m['role'] == 'assistant' %}{{ '### Response:\\n' + m['content'] + eos_token + '\\n' }}"
          "{% endif %}{% endfor %}"
          "{% if add_generation_prompt %}{{ '### Response:\\n' }}{% endif %}")


def missing_template(log):
    src = ART / "juno-scribe-lora-r16"
    model, tok = clone_base()
    model, tok, cfg = load(src, model, tok, check=True)
    training = json.loads((src / "training_args.json").read_text())
    dest = ART / "juno-scribe-lora-r16-no-template"
    package(model, tok, dest, training=training, include_template=False)
    rows, man = list_files(dest)
    issues = verify(dest)
    log(f"broken package bytes {man['total_bytes']}  files {[r['name'] for r in rows]}")
    log(f"verify issues: {issues}")
    # Force-load, do not restore a template.
    broken, tok_b = clone_base()
    try:
        load(dest, broken, tok_b, check=True, restore_template=True)
        raised = None
    except Exception as e:
        raised = f"{type(e).__name__}: {e}"
        log(f"honest load raised {raised}")
        broken, tok_b = clone_base()
        broken, tok_b, _ = load(dest, broken, tok_b, check=False, restore_template=False,
                                check_fingerprint=False)
    log(f"force-loaded chat_template is {tok_b.chat_template!r}")
    # apply_chat_template should fail without a template.
    crashed = None
    try:
        tok_b.apply_chat_template(scribe_messages(), add_generation_prompt=True, tokenize=False)
    except Exception as e:
        crashed = f"{type(e).__name__}: {e}"
        log(f"generate without template raised {crashed}")
    from kiln import scribe
    tok_b.chat_template = ALPACA
    sc, sample = evaluate(broken, tok_b, log)
    log(f"alpaca fallback format {sc['format']} all {sc['all']} stopped {sc['stopped']}")
    out = {"issues": issues, "honest_load": raised, "generate_crash": crashed,
           "score_fallback": sc, "sample_fallback": sample,
           "has_template_file": any(r["name"] == "chat_template.jinja" for r in rows),
           "n_files": len(rows), "total_bytes": man["total_bytes"]}
    release(model, tok, broken, tok_b)
    return out


def scribe_messages():
    from kiln import scribe
    from common import TEST
    return scribe.messages(TEST[0], False)


def wrong_revision(log):
    src = ART / "juno-scribe-lora-r16"
    honest, tok_h = clone_base()
    fp_h = fingerprint(honest)
    wrong, tok_w = clone_base()
    torch.manual_seed(1)
    with torch.no_grad():
        wrong.gpt_neox.embed_in.weight.add_(0.02 * torch.randn_like(wrong.gpt_neox.embed_in.weight))
    fp_w = fingerprint(wrong)
    log(f"honest fingerprint {fp_h}")
    log(f"noised fingerprint {fp_w}")
    log(f"fingerprints equal {fp_h == fp_w}")
    issues = verify(src, base_model=wrong)
    log(f"verify on noised base: {issues}")
    # Force-load the adapter onto the noised base.
    wrong, tok_w, cfg = load(src, wrong, tok_w, check=False, check_fingerprint=False)
    honest, tok_h, _ = load(src, honest, tok_h, check=True)
    probe = probe_text(tok_h)
    gap = compare(honest, wrong, tok_h, probe)
    log(f"honest vs wrong-base max_abs {gap['max_abs']:.3e}  argmax {gap['argmax_agree']:.3f}")
    sc_h, _ = evaluate(honest, tok_h, log)
    sc_w, sample_w = evaluate(wrong, tok_w, log)
    log(f"honest format {sc_h['format']} all {sc_h['all']}  wrong-base format {sc_w['format']} all {sc_w['all']}")
    out = {"issues": issues, "fp_honest": fp_h, "fp_wrong": fp_w,
           "fingerprints_equal": fp_h == fp_w, "gap": gap,
           "score_honest": sc_h, "score_wrong": sc_w, "sample_wrong": sample_w}
    release(honest, tok_h, wrong, tok_w)
    return out


if __name__ == "__main__":
    print("== missing-template ==")
    cached("missing-template", missing_template)
    print("== wrong-revision ==")
    cached("wrong-revision", wrong_revision)
