"""Three try-its: projector-only, unfreezing a frozen encoder, and a two-image binding."""
from __future__ import annotations

import math, time

import torch
import torch.nn.functional as F

from kiln.wren import encode
from kiln.peft.lora_from_scratch import trainable

from common import PROMPT, SEED, SIDES, cached, drop
from images import all_plates, batch, make_split, tensor
from train_lib import apply_recipe, grade, load_model, make_model, train_one, save_ckpt


def fuse_two(model, img_a, img_b, idx):
    vis = torch.cat([model.encode_image(img_a), model.encode_image(img_b)], dim=1)
    txt = model.lm.emb(idx)
    x = torch.cat([vis, txt], dim=1)
    pos = torch.arange(x.shape[1], device=x.device)
    for b in model.lm.blocks:
        x = b(x, pos)
    return model.lm.norm(x) @ model.lm.emb.weight.T, vis.shape[1]


def main():
    mixed_train, mixed_test = make_split("mixed", n_train=512, seed=SEED + 1)
    base_path = __import__("pathlib").Path(__file__).resolve().parent / "artifacts" / "train-base.pt"
    freeze_path = __import__("pathlib").Path(__file__).resolve().parent / "artifacts" / "train-freeze_enc.pt"

    def run_proj(log):
        model, meta = train_one("try-proj", mixed_train, recipe="proj_only",
                                init_path=str(base_path), steps=300, log=log)
        g = grade(model, mixed_test, log=log, tag="try-proj")
        drop(model)
        meta["grade"] = g
        return meta

    cached("try-proj", run_proj)

    def run_unfreeze(log):
        # Resume the frozen-encoder Lens and unfreeze the tower for a short recovery.
        model, ckpt = load_model(freeze_path, recipe="freeze_enc")
        for p in model.parameters():
            p.requires_grad = True
        n, frac = trainable(model)
        log(f"try-unfreeze start from freeze_enc  trainable {n}  frac {frac:.4f}")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.05)
        prompt_len = len(encode(PROMPT))
        recs = mixed_train
        steps, bs = 150, 16
        g = torch.Generator().manual_seed(SEED + 4)
        t0 = time.time()
        best_loss, best_state, hist = float("inf"), None, []
        model.train()
        for step in range(1, steps + 1):
            idx = torch.randint(0, len(recs), (bs,), generator=g).tolist()
            chunk = [recs[i] for i in idx]
            from train_lib import LensSet, collate
            rows = [LensSet.__getitem__(LensSet(chunk), i) for i in range(len(chunk))]
            imgs, pad, _, _ = collate(rows)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model(imgs, pad, targets=pad, prompt_len=prompt_len)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            val = float(loss.detach())
            if val < best_loss:
                best_loss = val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step == 1 or step % 50 == 0 or step == steps:
                hist.append({"step": step, "loss": round(val, 4)})
                log(f"try-unfreeze step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
        if best_state is not None:
            model.load_state_dict(best_state)
        wall = round(time.time() - t0, 1)
        path = __import__("pathlib").Path(__file__).resolve().parent / "artifacts" / "try-unfreeze.pt"
        save_ckpt(model, path, recipe="full", best_loss=round(best_loss, 4), steps=steps, wall_s=wall)
        log(f"try-unfreeze saved {path}  best_loss {best_loss:.4f}  steps {steps}  wall_s {wall}")
        model.eval()
        g = grade(model, mixed_test, log=log, tag="try-unfreeze")
        drop(model)
        return {"path": str(path), "best_loss": round(best_loss, 4), "steps": steps,
                "wall_s": wall, "hist": hist, "grade": g}

    cached("try-unfreeze", run_unfreeze)

    def run_multi(log):
        # Two plates whose laterality differs, so a swapped caption is a real lie.
        plates = all_plates()
        left = [r for r in plates if r["side"] == "L"]
        right = [r for r in plates if r["side"] == "R"]
        import random
        rng = random.Random(SEED + 5)
        rng.shuffle(left); rng.shuffle(right)
        pairs = list(zip(left, right))  # 32 opposite-side pairs
        test_pairs = pairs[:16]
        train_pairs = pairs[16:16 + 16] + pairs[16:16 + 16]  # 32 train rows, 16 unique

        def cap(a, b, swap=False):
            sa, sb = (b["side"], a["side"]) if swap else (a["side"], b["side"])
            return f"two {sa} {sb}"

        def generate_sides(model, a, b):
            ia, ib = tensor(a)[None], tensor(b)[None]
            idx = torch.tensor([encode(PROMPT)], dtype=torch.long)
            logits, nv = fuse_two(model, ia, ib, idx)
            out = idx
            for _ in range(16):
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                out = torch.cat([out, nxt], 1)
                if (nxt == 0).all() or out.shape[1] + nv >= model.lang_c.ctx:
                    break
                logits, _ = fuse_two(model, ia, ib, out)
            from kiln.wren import decode
            text = decode([t for t in out[0].tolist() if t != 0])
            return [p for p in text.split("A:")[-1].strip().split() if p in SIDES], text

        def train_and_grade(name, swap, steps=150):
            model, _ = load_model(base_path, recipe="full")
            for p in model.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.05)
            prompt_len = len(encode(PROMPT))
            g = torch.Generator().manual_seed(SEED + 6)
            t0 = time.time()
            best_loss, best_state = float("inf"), None
            model.train()
            for step in range(1, steps + 1):
                idx = torch.randint(0, len(train_pairs), (8,), generator=g).tolist()
                recs = [train_pairs[i] for i in idx]
                imgs_a = torch.stack([tensor(a) for a, _ in recs])
                imgs_b = torch.stack([tensor(b) for _, b in recs])
                caps = [cap(a, b, swap=swap) for a, b in recs]
                ids = [encode(PROMPT + c) for c in caps]
                T = max(len(s) for s in ids)
                pad = torch.zeros(len(ids), T, dtype=torch.long)
                for i, s in enumerate(ids):
                    pad[i, :len(s)] = torch.tensor(s)
                vis = torch.cat([model.encode_image(imgs_a), model.encode_image(imgs_b)], 1)
                txt = model.lm.emb(pad)
                x = torch.cat([vis, txt], dim=1)
                pos = torch.arange(x.shape[1], device=x.device)
                for blk in model.lm.blocks:
                    x = blk(x, pos)
                logits = model.lm.norm(x) @ model.lm.emb.weight.T
                nv = vis.shape[1]
                pred = logits[:, nv + prompt_len - 1:-1].contiguous()
                gold = pad[:, prompt_len:].contiguous()
                Tm = min(pred.shape[1], gold.shape[1])
                loss = F.cross_entropy(pred[:, :Tm].flatten(0, 1), gold[:, :Tm].flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                val = float(loss.detach())
                if val < best_loss:
                    best_loss, best_state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if best_state is not None:
                model.load_state_dict(best_state)
            wall = round(time.time() - t0, 1)
            model.eval()
            true_ok = swap_ok = parsed = 0
            with torch.no_grad():
                for a, b in test_pairs:
                    sides, _text = generate_sides(model, a, b)
                    if len(sides) >= 2:
                        parsed += 1
                        if sides[0] == a["side"] and sides[1] == b["side"]:
                            true_ok += 1
                        if sides[0] == b["side"] and sides[1] == a["side"]:
                            swap_ok += 1
            acc_true = round(true_ok / len(test_pairs), 4)
            acc_swap = round(swap_ok / len(test_pairs), 4)
            log(f"{name} two-image true {acc_true:.3f}  swapped_label {acc_swap:.3f}  "
                f"parsed_two {parsed}/{len(test_pairs)}  vis_tokens 128  "
                f"best_loss {best_loss:.4f}  wall_s {wall}  trained_swap {int(swap)}")
            drop(model)
            return {"exact": acc_true, "swap_exact": acc_swap, "parsed_two": parsed,
                    "n": len(test_pairs), "best_loss": round(best_loss, 4),
                    "wall_s": wall, "vis_tokens": 128, "swap": swap}

        honest = train_and_grade("try-multi", swap=False)
        swapped = train_and_grade("try-multi-swap", swap=True)
        return {"honest": honest, "swapped": swapped}

    cached("try-multi", run_multi)


if __name__ == "__main__":
    main()
