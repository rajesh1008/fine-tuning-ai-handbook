"""A resident bank of kiln LoRA adapters on one wrapped base model."""
from __future__ import annotations
import copy
import time
from pathlib import Path
import torch
from safetensors.torch import load_file
from kiln.peft.lora_from_scratch import LoraLinear
from kiln.artefact.package import load as load_adapter, verify


def lora_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoraLinear)]


def snapshot(model):
    """Copy A, B (and scale) for every LoraLinear."""
    rec = {}
    for name, mod in lora_modules(model):
        rec[name] = {
            "A": mod.A.detach().contiguous().cpu().clone(),
            "B": mod.B.detach().contiguous().cpu().clone(),
            "scale": float(mod.scale),
        }
    return rec


def bytes_of(rec):
    n = 0
    for slot in rec.values():
        n += slot["A"].numel() * slot["A"].element_size()
        n += slot["B"].numel() * slot["B"].element_size()
    return n


class AdapterBank:
    """Keep many adapters in RAM and copy one into the live LoraLinear slots."""

    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        self.adapters = {}  # name -> dict(rec, path, bytes, template)
        self.active = None
        self.templates = {}

    def ensure_wrapped(self, cfg_dir):
        if lora_modules(self.model):
            return
        # First registration wraps the base. Subsequent ones only copy tensors.
        load_adapter(cfg_dir, self.model, self.tok, restore_template=False,
                     check=True, check_fingerprint=True)

    # [listing: set-adapter]
    def set_adapter(self, name):
        if name == self.active:
            return 0.0
        rec = self.adapters[name]["rec"]
        t0 = time.perf_counter()
        with torch.no_grad():
            for path, mod in lora_modules(self.model):
                slot = rec[path]
                mod.A.copy_(slot["A"].to(mod.A.device, dtype=mod.A.dtype))
                mod.B.copy_(slot["B"].to(mod.B.device, dtype=mod.B.dtype))
                mod.scale = slot["scale"]
                mod.merged = False
        dt = time.perf_counter() - t0
        self.active = name
        if name in self.templates:
            self.tok.chat_template = self.templates[name]
        return dt
    # [/listing]

    def register(self, name, rec, path=None, template=None):
        self.adapters[name] = {
            "rec": rec,
            "path": str(path) if path else None,
            "bytes": bytes_of(rec),
        }
        if template is not None:
            self.templates[name] = template
        return self.adapters[name]["bytes"]

    def register_from_dir(self, name, out_dir, wrap=False, restore_template=True):
        out = Path(out_dir)
        if wrap or not lora_modules(self.model):
            self.ensure_wrapped(out)
        # After wrap, if this is the first load, modules already hold these weights.
        state = load_file(str(out / "adapter_model.safetensors"))
        rec = {}
        # If this adapter was just wrapped-and-loaded, snapshot it.
        # If the live slots hold a different adapter, build rec from the file.
        owned = dict(self.model.named_parameters())
        for k, v in state.items():
            # keys are like "gpt_neox.layers.0.attention.query_key_value.A"
            if k.endswith(".A"):
                stem = k[:-2]
                rec.setdefault(stem, {})
                rec[stem]["A"] = v.detach().contiguous().cpu().clone()
            elif k.endswith(".B"):
                stem = k[:-2]
                rec.setdefault(stem, {})
                rec[stem]["B"] = v.detach().contiguous().cpu().clone()
        # scale from config
        import json
        cfg = json.loads((out / "adapter_config.json").read_text())
        scale = float(cfg.get("lora_scale") or (float(cfg["lora_alpha"]) / int(cfg["r"])))
        for stem in rec:
            rec[stem]["scale"] = scale
        tmpl = None
        if restore_template and (out / "chat_template.jinja").exists():
            tmpl = (out / "chat_template.jinja").read_text()
        return self.register(name, rec, path=out, template=tmpl)

    def clone_as(self, src_name, new_name):
        rec = copy.deepcopy(self.adapters[src_name]["rec"])
        tmpl = self.templates.get(src_name)
        return self.register(new_name, rec, template=tmpl)

    def n_adapters(self):
        return len(self.adapters)

    def resident_bytes(self):
        return sum(v["bytes"] for v in self.adapters.values())

    def names(self):
        return list(self.adapters)
