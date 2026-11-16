"""Render a Hugging Face-style model card from a packaged adapter."""
import json
from pathlib import Path
from .package import CONFIG, ARGS, MANIFEST, TEMPLATE, sha256_file, WEIGHTS, CARD

# [listing: lineage]
def lineage_lines(cfg, man):
    """The provenance block a card must carry: base, revision, fingerprint, template."""
    return [
        f"- Base: `{cfg.get('base_model_name_or_path')}`",
        f"- Revision: `{cfg.get('base_revision')}`",
        f"- Base fingerprint: `{cfg.get('base_fingerprint')}`",
        f"- Adapter: **{cfg.get('peft_type')}**, rank **{cfg.get('r')}**, alpha **{cfg.get('lora_alpha')}**",
        f"- Chat template SHA-256: `{cfg.get('chat_template_sha256')}`",
        f"- Package bytes: **{man.get('total_bytes', 'unknown')}**",
    ]
# [/listing]




def render(pkg_dir, scores=None, extra=None):
    """Build a Markdown model card from the files already in the package."""
    out = Path(pkg_dir)
    cfg = json.loads((out / CONFIG).read_text())
    args = json.loads((out / ARGS).read_text()) if (out / ARGS).exists() else {}
    man = json.loads((out / MANIFEST).read_text()) if (out / MANIFEST).exists() else {}
    scores = scores or args.get("scores") or {}
    lines = [
        f"# {args.get('name', 'juno-scribe-adapter')}",
        "",
        "This is a **LoRA / QLoRA adapter**, not a standalone model. Load it on the "
        f"recorded base, **{cfg.get('base_model_name_or_path')}** at revision "
        f"`{cfg.get('base_revision')}`.",
        "",
        "## Intended use",
        "",
        args.get("intended_use", "Juno Scribe: turn a veterinary dictation into a four-line SOAP record. Lab artefact only."),
        "",
        "## Out of scope",
        "",
        args.get("out_of_scope", "Not for clinical use. The base model is a 14M-parameter research checkpoint."),
        "",
        "## Base model and lineage",
        "",
        *lineage_lines(cfg, man),
        "",
        "## Training",
        "",
        f"- Steps: {args.get('steps')}, learning rate: {args.get('lr')}, seed: {args.get('seed')}",
        f"- Train notes: {args.get('n_train')}, micro-batch: {args.get('mb')}, accumulation: {args.get('accum')}",
        "",
        "## Evaluation",
        "",
    ]
    if scores:
        for k, v in scores.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")
    lines += [
        "## Licence",
        "",
        args.get("licence", "Adapter code and weights: MIT. Base model (EleutherAI/pythia-14m): Apache-2.0."),
        "",
        "## Loading",
        "",
        "Use `kiln.artefact.load` on a fresh copy of the recorded base, then `verify` "
        "the manifest hashes, the chat template and the base fingerprint before serving.",
    ]
    if extra:
        lines += ["", "## Notes", ""] + [f"- {x}" for x in extra]
    return "\n".join(lines) + "\n"


def write_card(pkg_dir, scores=None, extra=None):
    text = render(pkg_dir, scores=scores, extra=extra)
    path = Path(pkg_dir) / CARD
    path.write_text(text)
    # Refresh the manifest so the card is hashed too.
    from .package import write_manifest
    write_manifest(pkg_dir)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path), "text": text}
