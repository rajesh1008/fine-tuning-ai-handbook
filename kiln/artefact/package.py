"""Package, verify, merge and (optionally) push a trained adapter.

The package is a directory: adapter weights, adapter_config.json, tokenizer
files, a standalone chat template, training_args.json, a SHA-256 manifest and
an optional model card. A local directory stands in for the Hugging Face Hub.
A real Hub upload is refused unless KILN_PUSH_HUB=1 is set.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
import hashlib, json, os, shutil, time
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import save_file, load_file
from kiln.peft.lora_from_scratch import LoraLinear, _swap, merge_all, unmerge_all
from kiln.peft.qlora import QLoraLinear, quantize

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
ARGS = "training_args.json"
MANIFEST = "manifest.json"
TEMPLATE = "chat_template.jinja"
CARD = "README.md"
BASE_REV = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"  # EleutherAI/pythia-14m @ main
FINGERPRINT_TENSORS = (
    "gpt_neox.embed_in.weight",
    "gpt_neox.layers.0.attention.query_key_value.weight",
    "lm_head.weight",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256((text or "").encode()).hexdigest()


# [listing: fingerprint]
def fingerprint(model):
    """SHA-256 of three frozen tensors, enough to catch a wrong base revision."""
    state = model.state_dict()
    h = hashlib.sha256()
    for name in FINGERPRINT_TENSORS:
        if name not in state:
            raise KeyError(f"cannot fingerprint a wrapped model: missing {name}")
        tensor = state[name].detach().contiguous().cpu()
        h.update(name.encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()
# [/listing]


def _kind(model):
    has_q = any(isinstance(m, QLoraLinear) for m in model.modules())
    has_l = any(isinstance(m, LoraLinear) for m in model.modules())
    return "QLORA" if has_q else ("LORA" if has_l else "NONE")


def _modules(model):
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, (LoraLinear, QLoraLinear)) and getattr(mod, "A", None) is not None:
            out.append((name, mod))
    return out


def adapter_state(model):
    """Collect only the trainable adapter tensors, keyed by module path."""
    state = {}
    meta = None
    for name, mod in _modules(model):
        state[f"{name}.A"] = mod.A.detach().contiguous().cpu()
        state[f"{name}.B"] = mod.B.detach().contiguous().cpu()
        if meta is None:
            q = isinstance(mod, QLoraLinear)
            meta = dict(r=int(mod.A.shape[0]), alpha=float(mod.alpha) if hasattr(mod, "alpha") else float(mod.scale * mod.A.shape[0]),
                        scale=float(mod.scale), kind="QLORA" if q else "LORA",
                        quant=dict(kind=mod.kind, block=mod.block, double=mod.double,
                                   dq_block=mod.dq_block) if q else None)
    return state, meta or {}


def adapter_config(model, tok, meta):
    names = [n for n, _ in _modules(model)]
    leaves = sorted({n.split(".")[-1] for n in names})
    info = adapter_state(model)[1]
    return {
        "peft_type": info.get("kind", _kind(model)),
        "base_model_name_or_path": meta.get("base_name", "EleutherAI/pythia-14m"),
        "base_revision": meta.get("base_revision", BASE_REV),
        "base_fingerprint": meta.get("base_fingerprint") or fingerprint(model),
        "r": info.get("r"),
        "lora_alpha": info.get("alpha"),
        "lora_scale": info.get("scale"),
        "target_modules": leaves,
        "wrapped_modules": names,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "fan_in_fan_out": False,
        "lora_dropout": 0.0,
        "quantization": info.get("quant"),
        "chat_template_sha256": sha256_text(getattr(tok, "chat_template", None)),
        "tokenizer_name": meta.get("base_name", "EleutherAI/pythia-14m"),
    }


# [listing: manifest]
def write_manifest(out_dir, extra=None):
    """Hash every file in the package except the manifest itself."""
    files = {}
    for p in sorted(Path(out_dir).iterdir()):
        if p.name == MANIFEST or not p.is_file():
            continue
        files[p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    man = {"format": "kiln.adapter.v1", "created_unix": int(time.time()),
           "files": files, "total_bytes": sum(v["bytes"] for v in files.values())}
    if extra:
        man.update(extra)
    Path(out_dir, MANIFEST).write_text(json.dumps(man, indent=2) + "\n")
    return man
# [/listing]


def list_files(out_dir):
    man = json.loads(Path(out_dir, MANIFEST).read_text()) if Path(out_dir, MANIFEST).exists() else None
    rows = []
    for p in sorted(Path(out_dir).iterdir()):
        if not p.is_file():
            continue
        rec = {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        if man and p.name in man.get("files", {}):
            rec["manifest"] = man["files"][p.name]["sha256"]
        rows.append(rec)
    return rows, man


def package(model, tok, out_dir, training=None, include_template=True, card=None, extra=None):
    """Write a complete adapter package. Does not mutate the live model."""
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    unmerge_all(model)
    state, _ = adapter_state(model)
    if not state:
        raise ValueError("no adapter tensors to package")
    save_file(state, str(out / WEIGHTS))
    meta = dict(training or {})
    cfg = adapter_config(model, tok, meta)
    (out / CONFIG).write_text(json.dumps(cfg, indent=2) + "\n")
    (out / ARGS).write_text(json.dumps(training or {}, indent=2) + "\n")
    tok.save_pretrained(out)
    template = tok.chat_template or ""
    if include_template:
        (out / TEMPLATE).write_text(template)
    else:
        # save_pretrained may write chat_template.jinja; remove it, and strip
        # the field from tokenizer_config.json so a later load cannot restore it.
        for leftover in (out / TEMPLATE, out / "chat_template.json"):
            if leftover.exists():
                leftover.unlink()
        cfg_path = out / "tokenizer_config.json"
        if cfg_path.exists():
            tc = json.loads(cfg_path.read_text())
            tc.pop("chat_template", None)
            cfg_path.write_text(json.dumps(tc, indent=2) + "\n")
    if card:
        (out / CARD).write_text(card if isinstance(card, str) else card)
    man = write_manifest(out, extra={"base_fingerprint": cfg["base_fingerprint"],
                                     "chat_template_sha256": cfg["chat_template_sha256"],
                                     "peft_type": cfg["peft_type"], **(extra or {})})
    return {"dir": str(out), "config": cfg, "manifest": man, "n_tensors": len(state)}


def _manifest_issues(out):
    man_path = Path(out) / MANIFEST
    if not man_path.exists():
        return ["missing manifest.json"]
    issues = []
    man = json.loads(man_path.read_text())
    for name, rec in man.get("files", {}).items():
        p = Path(out) / name
        if not p.exists() or sha256_file(p) != rec["sha256"]:
            issues.append(f"{'missing file' if not p.exists() else 'hash mismatch'} {name}")
    return issues


# [listing: verify]
def verify(out_dir, base_model=None, require_template=True):
    """Return a list of problem strings; an empty list means the package is intact."""
    out, issues = Path(out_dir), _manifest_issues(out_dir)
    for need in (WEIGHTS, CONFIG):
        if not (out / need).exists():
            issues.append(f"missing {need}")
    tmpl = (out / TEMPLATE).read_text() if (out / TEMPLATE).exists() else ""
    if require_template and not tmpl.strip():
        issues.append("missing chat_template.jinja")
    if base_model is not None:
        cfg = json.loads((out / CONFIG).read_text()) if (out / CONFIG).exists() else {}
        if fingerprint(base_model) != cfg.get("base_fingerprint"):
            issues.append("base_fingerprint mismatch")
    return issues
# [/listing]


def _wrap(model, cfg):
    kind = cfg.get("peft_type") or "LORA"
    targets = cfg.get("target_modules") or ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    if kind == "QLORA":
        from kiln.peft import apply_qlora
        q = cfg.get("quantization") or {}
        apply_qlora(model, targets, r=r, alpha=alpha, kind=q.get("kind", "nf4"),
                    block=q.get("block", 64), double=q.get("double", True),
                    dq_block=q.get("dq_block", 256))
    else:
        from kiln.peft import apply_lora
        apply_lora(model, targets, r=r, alpha=alpha)
    return model


def load(out_dir, base_model, tok, restore_template=True, check=True, check_fingerprint=True):
    """Mount a packaged adapter on a caller-supplied base model and tokenizer."""
    out = Path(out_dir)
    if check:
        issues = verify(out, base_model=base_model if check_fingerprint else None,
                        require_template=restore_template)
        if issues:
            raise ValueError("package verify failed: " + "; ".join(issues))
    cfg = json.loads((out / CONFIG).read_text())
    _wrap(base_model, cfg)
    state = load_file(str(out / WEIGHTS))
    owned = dict(base_model.named_parameters())
    missing = [k for k in state if k not in owned]
    if missing:
        raise KeyError(f"adapter tensors not in model: {missing[:4]}")
    with torch.no_grad():
        for k, v in state.items():
            owned[k].copy_(v.to(owned[k].device, dtype=owned[k].dtype))
    tmpl_path = out / TEMPLATE
    if restore_template and tmpl_path.exists():
        tok.chat_template = tmpl_path.read_text()
    elif restore_template:
        # Fall back to whatever tokenizer_config kept, if anything.
        pass
    else:
        tok.chat_template = None
    return base_model, tok, cfg


def _as_linear(weight, bias):
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    lin.weight.data.copy_(weight)
    if bias is not None:
        lin.bias.data.copy_(bias)
    return lin.requires_grad_(False)


# [listing: merge-dense]
def merge_dense(model):
    """Write each adapter residual into a dense nn.Linear and drop A, B."""
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoraLinear):
            mod.merge()
            _swap(model, name, _as_linear(mod.weight.data, mod.bias.data if mod.bias is not None else None))
        elif isinstance(mod, QLoraLinear):
            _swap(model, name, _as_linear(mod.dequant_weight() + mod.delta(),
                                          None if mod.bias is None else mod.bias.data))
    return model
# [/listing]


# [listing: merge-requant]
def merge_requantize(model):
    """QLoRA-only: dequantise, add the residual, quantise again, drop A and B."""
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, QLoraLinear):
            continue
        W = (mod.dequant_weight() + mod.delta()).detach()
        lin = nn.Linear(W.shape[1], W.shape[0], bias=mod.bias is not None)
        lin.weight.data.copy_(W)
        if mod.bias is not None:
            lin.bias.data.copy_(mod.bias.data)
        q = QLoraLinear(lin, r=0, kind=mod.kind, block=mod.block,
                        double=mod.double, dq_block=mod.dq_block)
        _swap(model, name, q)
    return model
# [/listing]


def delta_norm(model):
    acc = 0.0
    n = 0
    for _, mod in _modules(model):
        d = mod.delta().detach().float()
        acc += float(d.pow(2).sum())
        n += int(d.numel())
    return acc ** 0.5, n


def push_local(src, hub_root, repo_id):
    """Copy a package into a local directory that stands in for a Hub repo."""
    src = Path(src)
    man = json.loads((src / MANIFEST).read_text())
    snap_id = hashlib.sha256(json.dumps(man["files"], sort_keys=True).encode()).hexdigest()[:16]
    dest = Path(hub_root) / repo_id / "snapshots" / snap_id
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for p in src.iterdir():
        if p.is_file():
            shutil.copy2(p, dest / p.name)
    refs = Path(hub_root) / repo_id / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(snap_id + "\n")
    return {"repo_id": repo_id, "snapshot": snap_id, "path": str(dest)}


def pull_local(hub_root, repo_id, dest=None, ref="main"):
    """Resolve refs/main (or another ref) and copy that snapshot to dest."""
    root = Path(hub_root) / repo_id
    snap_id = (root / "refs" / ref).read_text().strip()
    src = root / "snapshots" / snap_id
    if dest is None:
        return {"repo_id": repo_id, "snapshot": snap_id, "path": str(src)}
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    return {"repo_id": repo_id, "snapshot": snap_id, "path": str(dest)}


# [listing: push-hub]
def push_to_hub(package_dir, repo_id, private=True, token=None):
    """Upload to the Hugging Face Hub. Refused unless KILN_PUSH_HUB=1 is set."""
    if os.environ.get("KILN_PUSH_HUB") != "1":
        raise PermissionError(
            "Refusing to push to the Hugging Face Hub. "
            "Set KILN_PUSH_HUB=1 to enable a real upload, and pass a token "
            "in HF_TOKEN, never in source.")
    from huggingface_hub import HfApi
    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(package_dir), repo_id=repo_id, repo_type="model")
    return f"https://huggingface.co/{repo_id}"
# [/listing]
