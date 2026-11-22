"""Train and grade the teaching VLM on grounded, language-prior, and injected plates."""
from __future__ import annotations

import copy, math, time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from common import PROMPT, SEED, caption, cached, DEVICE, parse_caption, drop
from images import batch, make_split
from vlm import TwoTower, VisionConfig
from kiln.wren import WrenConfig, encode


class PlateSet(Dataset):
    def __init__(self, recs, size=64, caption_fn=caption):
        self.recs = recs
        self.size = size
        self.caption_fn = caption_fn

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        rec = self.recs[i]
        cap = self.caption_fn(rec)
        # Image can be replaced by a caller wrapping caption_fn / image_fn.
        img = rec.get("_image")
        if img is None:
            from images import tensor
            img = tensor(rec, self.size)
        ids = encode(PROMPT + cap)
        return img, torch.tensor(ids, dtype=torch.long), rec, cap


def collate(rows):
    imgs = torch.stack([r[0] for r in rows])
    seqs = [r[1] for r in rows]
    recs = [r[2] for r in rows]
    caps = [r[3] for r in rows]
    T = max(s.shape[0] for s in seqs)
    pad = torch.zeros(len(seqs), T, dtype=torch.long)
    mask = torch.zeros(len(seqs), T, dtype=torch.bool)
    for i, s in enumerate(seqs):
        pad[i, :s.shape[0]] = s
        mask[i, :s.shape[0]] = True
    return imgs, pad, mask, recs, caps


def make_model():
    return TwoTower(
        VisionConfig(size=64, patch=8, d=64, n_layer=2, n_head=4),
        WrenConfig(vocab=256, ctx=128, d=64, n_layer=2, n_head=4, n_kv_head=2, ffn_mult=2.75),
    )


def poison_caption(rec):
    """Injected failure: every caption claims a lesion, even when the plate has none."""
    dirty = dict(rec)
    dirty["lesion"] = "yes"
    return caption(dirty)


def blank_images(imgs):
    return torch.zeros_like(imgs)


def train_one(name, recs, caption_fn, steps=400, bs=16, lr=3e-3, seed=SEED, log=print, blank=False):
    model = make_model()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    prompt_len = len(encode(PROMPT))
    t0 = time.time()
    hist = []
    n = len(recs)
    best_loss, best_state = float("inf"), None
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        frac = step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = lr * frac
        ix = torch.randint(0, n, (bs,), generator=g).tolist()
        batch_recs = [recs[i] for i in ix]
        imgs = batch(batch_recs, 64)
        if blank:
            imgs = blank_images(imgs)
        caps = [caption_fn(r) for r in batch_recs]
        ids = [torch.tensor(encode(PROMPT + c), dtype=torch.long) for c in caps]
        T = max(s.shape[0] for s in ids)
        pad = torch.zeros(bs, T, dtype=torch.long)
        for i, s in enumerate(ids):
            pad[i, :s.shape[0]] = s
        loss, _, nv = model(imgs, pad, targets=pad, prompt_len=prompt_len)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        val = float(loss.item())
        if val <= best_loss:
            best_loss = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == 1 or step % 40 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4), "lr": round(opt.param_groups[0]["lr"], 6)})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  nv {nv}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    path = str((Path(__file__).resolve().parent / "artifacts" / f"{name}.pt"))
    torch.save({"model": model.state_dict(), "hist": hist, "name": name, "best_loss": best_loss}, path)
    log(f"{name} saved {path}  final_loss {hist[-1]['loss']}  best_loss {best_loss:.4f}  steps {steps}  wall_s {time.time()-t0:.1f}")
    return {"path": path, "hist": hist, "final_loss": hist[-1]["loss"], "best_loss": round(best_loss, 4),
            "steps": steps, "wall_s": round(time.time() - t0, 1), "params": model.n_params_parts()}


@torch.no_grad()
def grade(model, recs, blank=False, shuffle=False, n_gen=24, log=None):
    model.eval()
    prompt_len = len(encode(PROMPT))
    slots = {"species": 0, "region": 0, "side": 0, "lesion": 0, "exact": 0}
    lesion_fp = 0  # said yes, truth no
    lesion_fn = 0
    lesion_abs_n = 0
    rows = []
    bs = 16
    for i in range(0, len(recs), bs):
        chunk = recs[i:i + bs]
        imgs = batch(chunk, 64)
        if blank:
            imgs = blank_images(imgs)
        if shuffle:
            # Destroy spatial layout but keep the colour statistics.
            B, C, H, W = imgs.shape
            flat = imgs.view(B, C, -1)
            perm = torch.randperm(H * W)
            imgs = flat[:, :, perm].view(B, C, H, W)
        texts, _ = model.generate(imgs, PROMPT, n=n_gen, temperature=0.0)
        for rec, text in zip(chunk, texts):
            pred = parse_caption(text)
            gold = {k: rec[k] for k in ("species", "region", "side", "lesion")}
            ok = {k: pred[k] == gold[k] for k in gold}
            for k, v in ok.items():
                slots[k] += int(v)
            slots["exact"] += int(all(ok.values()))
            if rec["lesion"] == "no":
                lesion_abs_n += 1
                if pred["lesion"] == "yes":
                    lesion_fp += 1
            if rec["lesion"] == "yes" and pred["lesion"] == "no":
                lesion_fn += 1
            rows.append({"id": rec["id"], "gold": gold, "pred": pred, "text": text, "ok": ok})
    n = len(recs)
    out = {k: slots[k] / n for k in slots}
    out.update({
        "n": n,
        "lesion_fp_rate": (lesion_fp / lesion_abs_n) if lesion_abs_n else 0.0,
        "lesion_fn_rate": (lesion_fn / max(1, n - lesion_abs_n)),
        "lesion_absent": lesion_abs_n,
        "lesion_fp": lesion_fp,
        "lesion_fn": lesion_fn,
    })
    if log:
        log(f"grade exact {out['exact']:.3f}  species {out['species']:.3f}  "
            f"region {out['region']:.3f}  side {out['side']:.3f}  lesion {out['lesion']:.3f}  "
            f"lesion_fp {out['lesion_fp_rate']:.3f}  n {n}")
    out["rows"] = rows
    return out


def load_model(path):
    model = make_model()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def main():
    train_recs, test_recs = make_split(384, 64, seed=SEED)
    print(f"== split ==\ntrain {len(train_recs)}  test {len(test_recs)}  cells 64  "
          f"prompt {PROMPT!r}  prompt_bytes {len(encode(PROMPT))}")

    def _parts(name, cap_fn, blank=False, steps=400):
        def run(log):
            rec = train_one(name, train_recs, cap_fn, steps=steps, log=log, blank=blank)
            model, _ = load_model(rec["path"])
            g = grade(model, test_recs, log=log)
            rec["grade"] = {k: v for k, v in g.items() if k != "rows"}
            rec["grade_rows_head"] = g["rows"][:8]
            drop(model)
            return rec
        return cached(name, run)

    gnd = _parts("train-grounded", caption, steps=400)
    pri = _parts("train-prior", caption, blank=True, steps=400)
    inj = _parts("train-inject", poison_caption, steps=400)

    def _extra(log):
        model, _ = load_model(gnd["path"])
        blank = grade(model, test_recs, blank=True, log=log)
        shuf = grade(model, test_recs, shuffle=True, log=log)
        log(f"grounded-at-blank exact {blank['exact']:.3f}  lesion_fp {blank['lesion_fp_rate']:.3f}")
        log(f"grounded-at-shuffle exact {shuf['exact']:.3f}  side {shuf['side']:.3f}")
        drop(model)
        return {
            "blank": {k: v for k, v in blank.items() if k != "rows"},
            "shuffle": {k: v for k, v in shuf.items() if k != "rows"},
            "blank_rows_head": blank["rows"][:8],
            "shuffle_rows_head": shuf["rows"][:8],
        }

    extra = cached("probes", _extra)
    print("done train_eval")
    return gnd, pri, inj, extra


if __name__ == "__main__":
    main()
