"""Shared train, grade, and freeze helpers for Juno Lens."""
from __future__ import annotations

import copy, math, time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

import importlib.util
from pathlib import Path as _P

def _load_ch46_vlm():
    import sys
    path = _P(__file__).resolve().parent.parent / "ch46" / "vlm.py"
    spec = importlib.util.spec_from_file_location("ch46_vlm", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ch46_vlm"] = mod
    spec.loader.exec_module(mod)
    return mod

_ch46 = _load_ch46_vlm()
TwoTower, VisionConfig = _ch46.TwoTower, _ch46.VisionConfig

from kiln.wren import WrenConfig, encode, decode
from kiln.peft import apply_lora, trainable

from common import ART, DEVICE, PROMPT, SEED, caption, parse_caption
from images import tensor


def make_model(ctx=192):
    # Context 192 leaves room for a two-image prefix (128 visual tokens) plus a short note.
    return TwoTower(
        VisionConfig(size=64, patch=8, d=64, n_layer=2, n_head=4),
        WrenConfig(vocab=256, ctx=ctx, d=64, n_layer=2, n_head=4, n_kv_head=2, ffn_mult=2.75),
    )


class LensSet(Dataset):
    def __init__(self, recs, caption_fn=caption, size=64):
        self.recs = recs
        self.caption_fn = caption_fn
        self.size = size

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        rec = self.recs[i]
        cap = self.caption_fn(rec)
        img = tensor(rec, self.size)
        ids = torch.tensor(encode(PROMPT + cap), dtype=torch.long)
        return img, ids, rec, cap


def collate(rows):
    imgs = torch.stack([r[0] for r in rows])
    seqs = [r[1] for r in rows]
    recs = [r[2] for r in rows]
    caps = [r[3] for r in rows]
    T = max(s.shape[0] for s in seqs)
    pad = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        pad[i, :s.shape[0]] = s
    return imgs, pad, recs, caps


def _cosine_lr(step, steps, lr, warm):
    if step <= warm:
        return lr * step / max(1, warm)
    t = (step - warm) / max(1, steps - warm)
    return 0.1 * lr + 0.9 * lr * 0.5 * (1 + math.cos(math.pi * t))


def attach_lora(model, where, r=8, alpha=16):
    """Wrap Linear layers whose names start with `where` ('lm.', 'encoder.', or both)."""
    prefixes = {"lm": ("lm.",), "encoder": ("encoder.",), "both": ("lm.", "encoder.")}[where]
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith(prefixes)]
    n = apply_lora(model, target_modules=names, r=r, alpha=alpha)
    return n


def apply_recipe(model, recipe):
    """Freeze or wrap the tower according to a named recipe. Returns a note."""
    if recipe == "full":
        for p in model.parameters():
            p.requires_grad = True
        n, frac = trainable(model)
        return f"recipe full  trainable {n}  frac {frac:.4f}  wrapped 0"
    if recipe == "freeze_enc":
        for p in model.parameters():
            p.requires_grad = True
        for p in model.encoder.parameters():
            p.requires_grad = False
        n, frac = trainable(model)
        return f"recipe freeze_enc  trainable {n}  frac {frac:.4f}  wrapped 0"
    if recipe == "proj_only":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.projector.parameters():
            p.requires_grad = True
        n, frac = trainable(model)
        return f"recipe proj_only  trainable {n}  frac {frac:.4f}  wrapped 0"
    if recipe in ("lora_lm", "lora_vis", "lora_both"):
        where = {"lora_lm": "lm", "lora_vis": "encoder", "lora_both": "both"}[recipe]
        wrapped = attach_lora(model, where)
        n, frac = trainable(model)
        return f"recipe {recipe}  trainable {n}  frac {frac:.4f}  wrapped {wrapped}"
    raise ValueError(recipe)


def save_ckpt(model, path, **meta):
    path = Path(path)
    torch.save({"model": model.state_dict(), **meta}, path)
    return str(path)


def load_model(path, recipe="full"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = make_model()
    # LoRA recipes wrap after the base weights are in place, then load the full state.
    rec = ckpt.get("recipe", recipe)
    if rec in ("lora_lm", "lora_vis", "lora_both"):
        model.load_state_dict({k: v for k, v in ckpt["model"].items() if ".A" not in k and ".B" not in k}, strict=False)
        apply_recipe(model, rec)
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt["model"])
        apply_recipe(model, rec)
    model.eval()
    return model, ckpt


def grade(model, recs, log=print, tag="grade"):
    """Exact match and slot rates, plus empty-case false-positive rates."""
    model.eval()
    n = len(recs)
    hits = dict(kind=0, species=0, region=0, side=0, lesion=0, form=0, drug=0, exact=0)
    n_slot = dict(kind=n, species=n, region=0, side=n, lesion=0, form=0, drug=0)
    lesion_absent = drug_absent = 0
    lesion_fp = drug_fp = 0
    rows = []
    bs = 8
    for i in range(0, n, bs):
        chunk = recs[i:i + bs]
        imgs = torch.stack([tensor(r) for r in chunk])
        texts, _ = model.generate(imgs, PROMPT, n=40, temperature=0.0)
        for rec, text in zip(chunk, texts):
            pred = parse_caption(text)
            gold_cap = caption(rec)
            exact = pred["kind"] == rec["kind"]
            if rec["kind"] == "plate":
                exact = exact and pred["species"] == rec["species"] and pred["region"] == rec["region"] \
                    and pred["side"] == rec["side"] and pred["lesion"] == rec["lesion"]
                n_slot["region"] += 1
                n_slot["lesion"] += 1
                if rec["lesion"] == "no":
                    lesion_absent += 1
                    if pred["lesion"] == "yes":
                        lesion_fp += 1
                if pred["region"] == rec["region"]:
                    hits["region"] += 1
                if pred["lesion"] == rec["lesion"]:
                    hits["lesion"] += 1
            else:
                exact = exact and pred["form"] == rec["form"] and pred["species"] == rec["species"] \
                    and pred["side"] == rec["side"] and pred["drug"] == rec["drug"]
                n_slot["form"] += 1
                n_slot["drug"] += 1
                if rec["drug"] == "none":
                    drug_absent += 1
                    if pred["drug"] not in (None, "none"):
                        drug_fp += 1
                if pred["form"] == rec["form"]:
                    hits["form"] += 1
                if pred["drug"] == rec["drug"]:
                    hits["drug"] += 1
            if pred["kind"] == rec["kind"]:
                hits["kind"] += 1
            if pred["species"] == rec["species"]:
                hits["species"] += 1
            if pred["side"] == rec["side"]:
                hits["side"] += 1
            if exact:
                hits["exact"] += 1
            rows.append({"id": rec["id"], "gold": gold_cap, "text": text, "exact": exact})
    def rate(num, den):
        return round(num / den, 4) if den else 0.0
    out = {
        "n": n,
        "exact": rate(hits["exact"], n),
        "kind": rate(hits["kind"], n),
        "species": rate(hits["species"], n),
        "side": rate(hits["side"], n),
        "region": rate(hits["region"], n_slot["region"]),
        "lesion": rate(hits["lesion"], n_slot["lesion"]),
        "form": rate(hits["form"], n_slot["form"]),
        "drug": rate(hits["drug"], n_slot["drug"]),
        "lesion_fp": rate(lesion_fp, lesion_absent),
        "drug_fp": rate(drug_fp, drug_absent),
        "lesion_absent": lesion_absent,
        "drug_absent": drug_absent,
        "n_plate": n_slot["lesion"],
        "n_form": n_slot["drug"],
    }
    # Split exact on plates vs forms.
    p_ok = sum(1 for rec, r in zip(recs, rows) if rec["kind"] == "plate" and r["exact"])
    f_ok = sum(1 for rec, r in zip(recs, rows) if rec["kind"] == "form" and r["exact"])
    out["plate_exact"] = rate(p_ok, out["n_plate"])
    out["form_exact"] = rate(f_ok, out["n_form"])
    # A "headline" metric that ignores empty cases, used to show how a benchmark can mislead.
    nonempty = [r for rec, r in zip(recs, rows)
                if (rec["kind"] == "plate" and rec["lesion"] == "yes")
                or (rec["kind"] == "form" and rec["drug"] != "none")]
    nonempty_ok = sum(1 for r in nonempty if r["exact"])
    out["nonempty_exact"] = rate(nonempty_ok, len(nonempty))
    out["n_nonempty"] = len(nonempty)
    log(f"{tag} exact {out['exact']:.3f}  plate {out['plate_exact']:.3f}  form {out['form_exact']:.3f}  "
        f"lesion_fp {out['lesion_fp']:.3f}  drug_fp {out['drug_fp']:.3f}  "
        f"nonempty {out['nonempty_exact']:.3f}  n {n}")
    out["rows_head"] = rows[:8]
    return out


def train_one(name, recs, recipe="full", init_path=None, caption_fn=caption,
             steps=300, bs=16, lr=3e-3, seed=SEED, log=print):
    model = make_model()
    if init_path:
        ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        # Load base (non-LoRA) weights, then apply the new recipe.
        base_sd = {k: v for k, v in ckpt["model"].items() if ".A" not in k and ".B" not in k}
        missing = model.load_state_dict(base_sd, strict=False)
        log(f"{name} loaded {init_path}  missing {len(missing.missing_keys)}  unexpected {len(missing.unexpected_keys)}")
    note = apply_recipe(model, recipe)
    log(note)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    prompt_len = len(encode(PROMPT))
    t0 = time.time()
    hist = []
    n = len(recs)
    best_loss, best_state = float("inf"), None
    warm = max(1, steps // 10)
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        batch = [LensSet.__getitem__(LensSet(recs, caption_fn), i) for i in idx]
        imgs, pad, _, _ = collate(batch)
        for pg in opt.param_groups:
            pg["lr"] = _cosine_lr(step, steps, lr, warm)
        opt.zero_grad(set_to_none=True)
        loss, _, _ = model(imgs, pad, targets=pad, prompt_len=prompt_len)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        val = float(loss.detach())
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == 1 or step % 40 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4), "lr": opt.param_groups[0]["lr"]})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    path = ART / f"{name}.pt"
    n_train, frac = trainable(model)
    save_ckpt(model, path, recipe=recipe, best_loss=round(best_loss, 4), final_loss=round(val, 4),
              steps=steps, wall_s=wall, trainable=n_train, frac=frac)
    log(f"{name} saved {path}  final_loss {val:.4f}  best_loss {best_loss:.4f}  "
        f"steps {steps}  wall_s {wall}  trainable {n_train}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4), "final_loss": round(val, 4),
                   "steps": steps, "wall_s": wall, "trainable": n_train, "frac": frac,
                   "recipe": recipe, "hist": hist}
