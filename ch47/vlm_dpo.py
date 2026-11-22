"""Direct preference optimisation on Lens, starting from the injected teacher run."""
from __future__ import annotations

import copy, math, time

import torch

from kiln.pref import dpo_loss
from kiln.wren import encode

from common import PROMPT, SEED, cached, caption, drop, poison_caption
from images import make_split, tensor
from train_lib import apply_recipe, grade, load_model, save_ckpt, trainable


def caption_logps(model, images, captions):
    """Sum of token log-probs of each caption given the image and the shared prompt."""
    # [listing: caption-logps]
    prompt_len = len(encode(PROMPT))
    ids = [encode(PROMPT + c) for c in captions]
    T = max(len(s) for s in ids)
    pad = torch.zeros(len(ids), T, dtype=torch.long)
    for i, s in enumerate(ids):
        pad[i, :len(s)] = torch.tensor(s)
    logits, nv = model.fuse(images, pad)
    logp = logits.log_softmax(-1)
    totals = []
    for i, s in enumerate(ids):
        acc = images.new_zeros(())
        for k, tok in enumerate(s[prompt_len:]):
            acc = acc + logp[i, nv + prompt_len - 1 + k, tok]
        totals.append(acc)
    return torch.stack(totals)
    # [/listing]


def wipe_caption(rec):
    """A rejected caption that deletes a real finding, so DPO sees both directions."""
    wiped = dict(rec)
    if rec["kind"] == "plate":
        wiped["lesion"] = "no"
    else:
        wiped["drug"] = "none"
    return caption(wiped)


def pair_rows(recs):
    rows = []
    for rec in recs:
        good = caption(rec)
        bad = poison_caption(rec)
        if good == bad:
            bad = wipe_caption(rec)
        if good != bad:
            rows.append((rec, good, bad))
    return rows


def main():
    def run(log):
        _, mixed_test = make_split("mixed", n_train=512, seed=SEED + 1)
        train, _ = make_split("mixed", n_train=512, seed=SEED + 2)
        pairs = pair_rows(train)
        log(f"dpo pairs {len(pairs)}  (gold caption differs from the injected teacher)")
        inject_path = __import__("pathlib").Path(__file__).resolve().parent / "artifacts" / "train-inject.pt"
        policy, ckpt = load_model(inject_path, recipe="full")
        ref = copy.deepcopy(policy)
        for p in ref.parameters():
            p.requires_grad = False
        ref.eval()
        for p in policy.parameters():
            p.requires_grad = True
        policy.train()
        n_train, frac = trainable(policy)
        log(f"dpo start from inject  trainable {n_train}  frac {frac:.4f}  beta {0.10}  nll_w {0.20}  lr 3e-4")
        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                                lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
        steps, bs, beta, nll_w = 80, 8, 0.10, 0.20
        g = torch.Generator().manual_seed(SEED + 3)
        t0 = time.time()
        hist = []
        best_loss, best_state = float("inf"), None
        for step in range(1, steps + 1):
            idx = torch.randint(0, len(pairs), (bs,), generator=g).tolist()
            recs = [pairs[i][0] for i in idx]
            chosen = [pairs[i][1] for i in idx]
            rejected = [pairs[i][2] for i in idx]
            imgs = torch.stack([tensor(r) for r in recs])
            pol_c = caption_logps(policy, imgs, chosen)
            pol_r = caption_logps(policy, imgs, rejected)
            with torch.no_grad():
                ref_c = caption_logps(ref, imgs, chosen)
                ref_r = caption_logps(ref, imgs, rejected)
            dpo, stats = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta)
            nll = -pol_c.mean()
            loss = dpo + nll_w * nll
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            val = float(loss.detach())
            if val < best_loss:
                best_loss = val
                best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            if step == 1 or step % 40 == 0 or step == steps:
                hist.append({"step": step, "loss": round(val, 4),
                             "acc": round(stats["accuracy"], 4),
                             "margin": round(stats["margin"], 4)})
                log(f"train-dpo step {step:4d}  loss {val:.4f}  dpo {float(dpo.detach()):.4f}  nll {float(nll.detach()):.4f}  "
                    f"acc {stats['accuracy']:.3f}  margin {stats['margin']:.3f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
        if best_state is not None:
            policy.load_state_dict(best_state)
        wall = round(time.time() - t0, 1)
        path = __import__("pathlib").Path(__file__).resolve().parent / "artifacts" / "train-dpo.pt"
        save_ckpt(policy, path, recipe="full", best_loss=round(best_loss, 4),
                  steps=steps, wall_s=wall, beta=beta)
        log(f"train-dpo saved {path}  best_loss {best_loss:.4f}  steps {steps}  wall_s {wall}")
        policy.eval()
        g = grade(policy, mixed_test, log=log, tag="train-dpo")
        drop(policy, ref)
        return {
            "path": str(path),
            "best_loss": round(best_loss, 4),
            "steps": steps,
            "wall_s": wall,
            "beta": beta,
            "n_pairs": len(pairs),
            "hist": hist,
            "grade": g,
        }

    cached("train-dpo", run)

    def run_sft(log):
        from images import make_split
        from train_lib import train_one, grade
        from common import SEED, drop
        mixed_train, mixed_test = make_split("mixed", n_train=512, seed=SEED + 1)
        inject_path = __import__("pathlib").Path(__file__).resolve().parent / "artifacts" / "train-inject.pt"
        # The same step budget as the official DPO run, on gold captions.
        model, meta = train_one("train-sft-repair", mixed_train, recipe="full",
                                init_path=str(inject_path), steps=80, lr=1e-3, log=log)
        g = grade(model, mixed_test, log=log, tag="train-sft-repair")
        drop(model)
        meta["grade"] = g
        return meta

    cached("train-sft-repair", run_sft)



if __name__ == "__main__":
    main()
